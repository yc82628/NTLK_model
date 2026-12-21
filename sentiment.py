"""
sentiment.py — VADER (with data-driven threshold tuning) and
DistilBERT (with class weighting and confidence scoring).

MEMORY NOTES
------------
- Tokenisation is lazy (datasets.map) and UNPADDED; a DataCollatorWithPadding
  pads each *batch* to its own longest sequence at train time. The old code
  padded every review to MAX_SEQ_LEN up front, holding a huge dense integer
  block in RAM before training even started.
- Prediction runs in mini-batches, so we never build one giant padded tensor
  over all 50k reviews at once.
- fp16 is enabled automatically on CUDA (halves GPU memory, speeds training).

DEVICES
-------
Runs on an NVIDIA GPU (cuda), Apple silicon (mps) or the CPU; hardware.py sets
config.DEVICE and the batch sizes. On CPU, training uses a capped subset
(config.TRAIN_MAX_REVIEWS); `load_finetuned()` reuses a model trained elsewhere.
"""

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    Trainer,
    TrainingArguments,
)
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import inspect

import config
import text_cleaning

def get_device() -> str:
    """config.DEVICE as set by hardware.py, or the best available device."""
    if config.DEVICE != "auto":
        return config.DEVICE
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True   # free speed on RTX GPUs
    torch.backends.cudnn.allow_tf32 = True


def _cap(df: pd.DataFrame, n) -> pd.DataFrame:
    """Stratified subsample of at most n rows (same class mix), or df itself."""
    if not n or len(df) <= n:
        return df
    frac = n / len(df)
    return (df.groupby(config.LABEL_COL, group_keys=False)
              .sample(frac=frac, random_state=config.RANDOM_STATE))


def _encode(tokenizer, texts):
    """Tokenise to unpadded ids using the configured truncation strategy."""
    if config.TRUNCATION_STRATEGY == "head_tail":
        return text_cleaning.encode_head_tail(
            tokenizer, texts, config.MAX_SEQ_LEN, config.HEAD_FRACTION
        )
    return tokenizer(list(texts), truncation=True, max_length=config.MAX_SEQ_LEN)


# ── VADER ──────────────────────────────────────────────────────────────
VADER_TEXT_COL = "bert_text"   # normalised text: no ASCII art / markup, but
                               # keeps caps, "!!!", emoticons that VADER uses


def vader_compound(texts: pd.Series) -> pd.Series:
    """VADER compound score for every text. Computed ONCE and reused."""
    analyzer = SentimentIntensityAnalyzer()
    return texts.astype(str).map(lambda x: analyzer.polarity_scores(x)["compound"])


def tune_vader_threshold(df_val: pd.DataFrame, analyzer=None):
    """
    Sweep thresholds 0.00 → 0.30 and pick the one maximising macro-F1
    against the actual recommendation labels, rather than trusting
    VADER's generic 0.05 social-media default blindly.

    Uses df_val["vader_compound"] if already computed (no second VADER pass).
    """
    if "vader_compound" in df_val.columns:
        compounds = df_val["vader_compound"]
    else:
        compounds = vader_compound(df_val[VADER_TEXT_COL])
    y_true = df_val[config.LABEL_COL].values

    best_t, best_f1 = 0.05, -1
    results = []
    for t in np.arange(0.00, 0.31, 0.02):
        preds = (compounds >= t).astype(int)
        f1 = f1_score(y_true, preds, average="macro", zero_division=0)
        results.append((t, f1))
        if f1 > best_f1:
            best_f1, best_t = f1, t

    print(f"[VADER-TUNE] Best threshold = {best_t:.2f} "
          f"(macro-F1={best_f1:.4f}) vs default 0.05")
    return best_t, results


def run_vader(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    if "vader_compound" not in df.columns:
        df["vader_compound"] = vader_compound(df[VADER_TEXT_COL])
    df["vader_label"] = df["vader_compound"].apply(
        lambda c: "positive" if c >= threshold
        else ("negative" if c <= -threshold else "neutral")
    )
    df["vader_pred"] = (df["vader_label"] == "positive").astype(int)
    df["vader_neutral"] = (df["vader_label"] == "neutral").astype(int)
    return df


# ── DistilBERT ─────────────────────────────────────────────────────────
class WeightedTrainer(Trainer):
    """Trainer subclass that applies class weights to correct for
    Steam's typical positive-label skew."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def fine_tune_distilbert(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Fine-tune distilbert-base-uncased with class weighting."""
    device = get_device()
    n_full = len(train_df)
    train_df = _cap(train_df, config.TRAIN_MAX_REVIEWS)
    test_df = _cap(test_df, config.EVAL_MAX_REVIEWS)
    if len(train_df) < n_full:
        print(f"[{device.upper()}] Training on {len(train_df):,} of {n_full:,} "
              f"reviews, {config.EPOCHS} epoch(s), {config.MAX_SEQ_LEN} tokens "
              f"(validation: {len(test_df):,})")
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=train_df[config.LABEL_COL].values,
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    print(f"[WEIGHTS] Class weights (0=Not Rec., 1=Rec.): {class_weights}")

    tokenizer = DistilBertTokenizerFast.from_pretrained(config.MODEL_NAME)

    # [MEM] lazy, unpadded tokenisation into an Arrow-backed dataset
    def make_ds(texts, labels):
        ds = Dataset.from_dict({"text": list(texts), "labels": list(labels)})
        ds = ds.map(
            lambda b: _encode(tokenizer, b["text"]),
            batched=True,
            remove_columns=["text"],
        )
        return ds

    tr_ds = make_ds(train_df["bert_text"], train_df[config.LABEL_COL])
    val_ds = make_ds(test_df["bert_text"], test_df[config.LABEL_COL])

    collator = DataCollatorWithPadding(tokenizer)   # [MEM] per-batch padding

    model = DistilBertForSequenceClassification.from_pretrained(
        config.MODEL_NAME, num_labels=2
    )

    # [SPEED] batch reviews of similar length together so short reviews are not
    # padded out to the longest one in a random batch. The option was renamed
    # in transformers 5 (group_by_length -> train_sampling_strategy).
    ta_params = inspect.signature(TrainingArguments).parameters
    if "train_sampling_strategy" in ta_params:
        length_kw = {"train_sampling_strategy": "group_by_length"}
    elif "group_by_length" in ta_params:
        length_kw = {"group_by_length": True}
    else:
        length_kw = {}

    args = TrainingArguments(
        **length_kw,
        output_dir=f"{config.MODEL_DIR}/distilbert_steam",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config.LEARNING_RATE,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE * 2,
        gradient_accumulation_steps=config.GRAD_ACCUM,   # small GPUs: 8 x 2 = 16
        num_train_epochs=config.EPOCHS,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=1,                       # [MEM] keep only the best checkpoint
        fp16=(device == "cuda"),                  # [MEM] half precision on NVIDIA only
        use_cpu=(device == "cpu"),
        dataloader_pin_memory=(device == "cuda"),
        logging_steps=100,
        report_to="none",
    )

    def compute_metrics(pred):
        labels = pred.label_ids
        preds = pred.predictions.argmax(-1)
        _, _, f1, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0
        )
        return {"f1_macro": f1, "accuracy": accuracy_score(labels, preds)}

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=tokenizer,   # transformers >=4.46 (was tokenizer=)
        compute_metrics=compute_metrics,
        class_weights=class_weights_tensor,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=config.EARLY_STOPPING_PATIENCE
        )],
    )
    trainer.train()

    # Save the best model on its own (no optimizer state, ~255 MB) so later
    # runs, or another machine, can skip training with --model.
    final_dir = os.path.join(config.MODEL_DIR, "distilbert_final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[DistilBERT] Saved fine-tuned model to {final_dir} "
          f"(reuse with: python main.py --model {final_dir})")
    return trainer, tokenizer


def load_finetuned(path: str):
    """Load a fine-tuned model + tokenizer saved by an earlier run."""
    device = get_device()
    tokenizer = DistilBertTokenizerFast.from_pretrained(path)
    model = DistilBertForSequenceClassification.from_pretrained(path).to(device)
    print(f"[DistilBERT] Loaded fine-tuned model from {path} on {device} "
          f"(training skipped)")
    return model, tokenizer


def release_training_memory(trainer):
    """
    Free the optimizer/scheduler state and cached GPU blocks left over from
    training before bulk inference (frees ~0.5 GB of GPU memory for reuse).
    """
    import gc
    trainer.optimizer = None
    trainer.lr_scheduler = None
    gc.collect()
    # Deliberately NO torch.cuda.empty_cache(): freed blocks stay in PyTorch's
    # cache and are reused for inference. Handing them back to the Windows
    # driver made later large allocations fall back to slow shared memory.
    if torch.cuda.is_available():
        print(f"[GPU] After training cleanup: "
              f"{torch.cuda.memory_allocated() / 2**30:.2f} GB allocated, "
              f"{torch.cuda.memory_reserved() / 2**30:.2f} GB reserved")


@torch.inference_mode()
def distilbert_predict_with_confidence(trainer, texts: pd.Series, tokenizer,
                                       batch_size: int = None):
    """
    Return (predicted_label, confidence, prob_positive).

    - predicted_label : 0/1 argmax prediction
    - confidence      : probability of the WINNING class (used for the
                        confidence-filtered divergence metric)
    - prob_positive   : probability of class 1 = "Recommended". This is the
                        score ROC-AUC and precision-recall curves need; using
                        `confidence` there would be wrong, because it collapses
                        both classes onto one scale.

    [SPEED] All texts are tokenised once up front (fast batched tokenizer),
    then SORTED BY LENGTH so each batch pads only to its own longest review
    (random order pads a 30-token review to 256 whenever a long one shares its
    batch). fp16 autocast on GPU. Results are returned in the original order.

    Accepts a Trainer or a bare model. batch_size (optional) additionally caps
    the number of reviews per batch; the token budget is the main limit.
    """
    model = getattr(trainer, "model", trainer)
    model.eval()
    max_tokens = config.PREDICT_MAX_TOKENS
    ids = _encode(tokenizer, list(texts))["input_ids"]
    n = len(ids)
    lengths = np.array([len(s) for s in ids])
    order = np.argsort(lengths, kind="stable")

    # [MEM] Token-budget batches: many short reviews or a few long ones, so
    # every batch needs about the same GPU memory. A fixed batch of 128 long
    # reviews needed big fresh GPU blocks; on Windows, once the cache had been
    # emptied, those spilled into shared system RAM and ran ~5x slower.
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > max_tokens:
            batches.append(cur)
            cur = []
        cur.append(i)
        if batch_size and len(cur) >= batch_size:
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)

    probs_all = np.empty((n, 2), dtype=np.float32)
    use_amp = model.device.type == "cuda"
    for idx in batches:
        enc = tokenizer.pad({"input_ids": [ids[i] for i in idx]},
                            return_tensors="pt").to(model.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(**enc).logits
        probs_all[idx] = torch.softmax(logits.float(), dim=1).cpu().numpy()

    return (probs_all.argmax(axis=1), probs_all.max(axis=1), probs_all[:, 1])