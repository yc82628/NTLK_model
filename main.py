"""
main.py — Orchestrates the full Steam review NLP pipeline.

Run this after completing the setup steps in README.md:
    python check_gpu.py         # verify GPU first
    python download_data.py     # pull datasets from Kaggle
    python split_by_year.py     # once: split the 8 GB CSV into yearly files
    python main.py --year 2019  # analyse one year (results/year_2019/)
    python main.py              # or: sample from the full CSV, as before

Low-memory / other machines (see hardware.py; detected automatically):
    python hardware.py                      # what was detected, which profile
    python main.py --year 2019 --profile low      # 8 GB machines
    python main.py --year 2019 --max-ram 3        # profile for a 3 GB budget
    python main.py --year 2019 --device cpu       # no GPU
    python main.py --year 2019 --model results/year_2019/models/distilbert_final
"""

import argparse
import gc
import time

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import bot_detection
import config
import divergence
import evaluation
import hardware
import memlog
import preprocessing
import sentiment
import topic_modelling


def main():
    parser = argparse.ArgumentParser(description="Steam review NLP pipeline")
    parser.add_argument("--year", type=int, default=config.YEAR,
                        help="analyse only reviews written in this year "
                             "(needs split_by_year.py); omit for the full CSV")
    parser.add_argument("--profile", default=config.PROFILE,
                        choices=["auto", "full", "standard", "low"],
                        help="memory profile; auto picks one from the RAM free")
    parser.add_argument("--max-ram", type=float, default=None, metavar="GB",
                        help="RAM budget in GB used to pick the profile")
    parser.add_argument("--device", default=config.DEVICE,
                        choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--model", default=config.PRETRAINED_MODEL_DIR,
                        metavar="DIR", help="reuse a fine-tuned DistilBERT "
                        "folder instead of training (e.g. .../distilbert_final)")
    parser.add_argument("--out", default=config.BASE_OUT_DIR, metavar="DIR",
                        help="results folder (default ./results)")
    args = parser.parse_args()
    config.BASE_OUT_DIR = args.out
    config.set_year(args.year)
    config.PRETRAINED_MODEL_DIR = args.model

    start_time = time.time()
    tracker = memlog.StepTracker()
    config.ensure_dirs()

    hardware.configure(args.profile, args.device, args.max_ram)
    print(f"[RUN] Data: {'year ' + str(config.YEAR) if config.YEAR else 'full CSV'}"
          f" | outputs: {config.OUT_DIR}")

    # ── Step 1: Load, merge genre, sample, preprocess ──────────────────
    tracker.step("STEP 1 — DATA LOADING & PREPROCESSING")
    df = preprocessing.load_merge_and_sample()
    df = preprocessing.preprocess(df)

    # ── Step 2: VADER with tuned threshold ─────────────────────────────
    tracker.step("STEP 2 — VADER SENTIMENT ANALYSIS")
    # [SPEED] score every review once; tuning reuses these scores
    t0 = time.time()
    df["vader_compound"] = sentiment.vader_compound(df[sentiment.VADER_TEXT_COL])
    print(f"[VADER] Scored {len(df):,} reviews in {time.time() - t0:.1f}s")
    tunable = df[df["is_noise"] == 0] if config.EXCLUDE_NOISE_FROM_TRAINING else df
    val_for_tuning = tunable.sample(frac=0.1, random_state=config.RANDOM_STATE)
    best_threshold, sweep_results = sentiment.tune_vader_threshold(val_for_tuning)
    df = sentiment.run_vader(df, threshold=best_threshold)
    evaluation.save_vader_threshold_plot(sweep_results, best_threshold)

    # ── Step 3: Group-based train/test split ───────────────────────────
    tracker.step("STEP 3 — GROUP-BASED TRAIN/TEST SPLIT")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=config.RANDOM_STATE)
    train_idx, test_idx = next(gss.split(df, groups=df[config.GAME_COL]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df[config.GAME_COL]) & set(test_df[config.GAME_COL])
    print(f"Train: {len(train_df):,} | Test: {len(test_df):,}")
    print(f"Games shared between train/test: {len(overlap)} (should be 0)")

    # ── Step 4: DistilBERT fine-tuning ──────────────────────────────────
    tracker.step("STEP 4 — DISTILBERT FINE-TUNING")
    if config.EXCLUDE_NOISE_FROM_TRAINING:
        fit_train = train_df[train_df["is_noise"] == 0]
        fit_val = test_df[test_df["is_noise"] == 0]
        print(f"[NOISE] Training on {len(fit_train):,} clean reviews "
              f"({len(train_df) - len(fit_train):,} noise-flagged left out)")
    else:
        fit_train, fit_val = train_df, test_df
    if config.PRETRAINED_MODEL_DIR:
        trainer, tokenizer = sentiment.load_finetuned(config.PRETRAINED_MODEL_DIR)
        print("[NOTE] Test metrics are only fair if this model was trained on "
              "the same sample and settings (its test games unseen in training).")
    else:
        trainer, tokenizer = sentiment.fine_tune_distilbert(fit_train, fit_val)
        sentiment.release_training_memory(trainer)

    # [SPEED] predict ONCE over the whole corpus; the test rows are a subset,
    # so slice them out instead of running the model over them a second time
    t0 = time.time()
    pred, conf, prob_pos = sentiment.distilbert_predict_with_confidence(
        trainer, df["bert_text"], tokenizer
    )
    print(f"[DistilBERT] Scored {len(df):,} reviews in {time.time() - t0:.1f}s")
    df["distilbert_pred"], df["distilbert_confidence"] = pred, conf
    df["distilbert_prob_positive"] = prob_pos
    test_df["distilbert_pred"] = pred[test_idx]
    test_df["distilbert_confidence"] = conf[test_idx]
    test_df["distilbert_prob_positive"] = prob_pos[test_idx]
    # [MEM] the model, tokenised datasets and trainer are not needed again
    del trainer
    gc.collect()
    # NOTE: test_df already carries the correct vader_pred/vader_neutral/vader_compound
    # from the Step 3 split (VADER ran on the full df in Step 2). The previous
    # `df.loc[test_df.index, ...]` line looked up the reset 0..N index as *labels*
    # and silently pulled the wrong rows, corrupting every VADER metric. Removed.

    # ── Step 5: Evaluate classifiers ─────────────────────────────────────
    tracker.step("STEP 5 — CLASSIFIER EVALUATION")
    # Headline metrics on reviews that actually contain scorable text; the
    # all-reviews numbers are kept alongside so the effect of filtering is visible.
    test_all = test_df
    if config.EXCLUDE_NOISE_FROM_TRAINING:
        test_df = test_df[test_df["is_noise"] == 0].reset_index(drop=True)
    n_test_neg = int((test_all[config.LABEL_COL] == 0).sum())
    if n_test_neg < config.MIN_TEST_NEGATIVES:
        print(f"[WARN] Only {n_test_neg} 'not recommended' reviews in the test set "
              f"(< {config.MIN_TEST_NEGATIVES}): macro F1 and the negative-class "
              f"scores below are NOT reliable for this run.")
    subsets = ([("clean", test_df), ("all", test_all)]
               if config.EXCLUDE_NOISE_FROM_TRAINING else [("all", test_all)])
    metrics = []
    for subset_name, d in subsets:
        for model_name, col in (("VADER", "vader_pred"), ("DistilBERT", "distilbert_pred")):
            m = evaluation.eval_classifier(d[config.LABEL_COL], d[col],
                                           f"{model_name} [{subset_name} test reviews]")
            m.update(model=model_name, subset=subset_name, n=len(d))
            metrics.append(m)
    pd.DataFrame(metrics).to_csv(f"{config.TABLE_DIR}/sentiment_metrics.csv", index=False)

    evaluation.save_confusion_matrix(
        test_df[config.LABEL_COL], test_df["vader_pred"],
        "VADER Confusion Matrix", "vader_cm.png",
    )
    evaluation.save_confusion_matrix(
        test_df[config.LABEL_COL], test_df["distilbert_pred"],
        "DistilBERT Confusion Matrix", "distilbert_cm.png",
    )

    # Threshold-independent comparison. VADER is scored by its raw compound
    # polarity and DistilBERT by its probability of "recommended", so neither
    # depends on a chosen cut-off.
    score_dict = {
        "VADER (compound score)": test_df["vader_compound"].values,
        "DistilBERT (P of recommended)": test_df["distilbert_prob_positive"].values,
    }
    auc_results = evaluation.save_roc_curves(test_df[config.LABEL_COL], score_dict)
    ap_results = evaluation.save_pr_curves(test_df[config.LABEL_COL], score_dict)

    pd.DataFrame([
        {"model": k, "roc_auc": auc_results[k], "average_precision": ap_results[k]}
        for k in auc_results
    ]).to_csv(f"{config.TABLE_DIR}/ranking_metrics.csv", index=False)

    # ── Step 6: Topic modelling ──────────────────────────────────────────
    tracker.step("STEP 6 — LDA TOPIC MODELLING")
    lda_model, lda_vec, best_k, lda_coh, lda_words, lda_scores = topic_modelling.run_lda(df)
    pd.DataFrame(lda_words).to_csv(f"{config.TABLE_DIR}/lda_top_words.csv", index=False)
    evaluation.save_lda_k_selection_plot(lda_scores, best_k)
    del lda_model, lda_vec                 # [MEM] only the top words are used later
    hardware.release_workers()             # [MEM] idle LDA worker processes
    gc.collect()

    tracker.step("STEP 7 — BERTOPIC (WITH STABILITY CHECK)")
    topic_model, bert_coh, bert_words, bert_run_scores = (
        topic_modelling.run_bertopic_with_stability_check(df)
    )
    pd.DataFrame.from_dict(bert_words, orient="index").to_csv(
        f"{config.TABLE_DIR}/bertopic_top_words.csv"
    )
    evaluation.save_coherence_comparison(lda_coh, bert_coh, bert_run_scores)
    del topic_model                        # [MEM] topics are stored in df
    gc.collect()

    # ── Step 8: Divergence analysis ──────────────────────────────────────
    tracker.step("STEP 8 — DIVERGENCE ANALYSIS")
    df = divergence.compute_divergence(df)
    div_table = divergence.divergence_by_genre(df)
    print(div_table.to_string(index=False))
    div_table.to_csv(f"{config.TABLE_DIR}/divergence_by_genre.csv", index=False)

    topic_div = divergence.divergence_by_topic(df)
    topic_div.to_csv(f"{config.TABLE_DIR}/divergence_by_topic.csv")

    # Readable heatmap: top-volume topics only, low-count cells suppressed
    evaluation.save_divergence_heatmap_readable(
        df, topic_col="bertopic_topic",
        fname="divergence_heatmap.png",
        title="Sentiment vs Rating Disagreement, by Genre and Topic",
    )
    # Plain bar chart — the most readable summary for non-technical readers
    evaluation.save_divergence_by_genre_bar(div_table)

    # ── Step 9: Bot / adversarial detection ──────────────────────────────
    tracker.step("STEP 9 — REVIEW AUTHENTICITY SCREENING")
    df = bot_detection.extract_bot_features(df)
    flag_table = bot_detection.summarise_provenance_flags(df)
    flag_table.to_csv(f"{config.TABLE_DIR}/authenticity_flags.csv", index=False)
    df = bot_detection.run_bot_detection(df)
    evaluation.save_authenticity_flag_chart(flag_table)
    evaluation.save_bot_feature_plots(df)

    # ── Step 10: Save final annotated dataset ────────────────────────────
    tracker.step("STEP 10 — SAVING RESULTS")
    df.to_csv(f"{config.OUT_DIR}/annotated_reviews.csv", index=False)

    tracker.finish()
    elapsed = (time.time() - start_time) / 60
    print(f"\nPipeline complete in {elapsed:.1f} minutes.")
    print(f"All results saved to '{config.OUT_DIR}/'")


if __name__ == "__main__":
    main()