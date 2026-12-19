# Steam NLP Pipeline — Local VS Code Setup

A pipeline comparing lexicon-based (VADER) and transformer-based (DistilBERT)
sentiment against Steam's binary recommendation label, with LDA and BERTopic
topic modelling, genre/topic divergence analysis, and review authenticity
screening.

---

## Quick start (already set up?)

```bash
venv\Scripts\activate        # Windows
python split_by_year.py      # once (~2 min): yearly files in data/yearly/
python main.py --year 2019   # one year  -> results/year_2019/
python run_years.py          # every year, one after another -> results/yearly_summary.csv
python main.py               # or: sample from the full CSV -> results/
```
A full run takes ~25 min on an RTX 5070 Laptop and peaks at ~4.5 GB RAM.
Samples are cached, so a repeat run skips data loading — see *Caching* below.

---

## Running on other machines (8 GB RAM, no GPU, Mac)

`main.py` now checks the machine before it starts and picks settings that fit:

```bash
python hardware.py                              # what it detected, which profile
python main.py --year 2019                      # automatic
python main.py --year 2019 --profile low        # force the 8 GB profile
python main.py --year 2019 --max-ram 3          # or: the profile for a 3 GB budget
python main.py --year 2019 --device cpu         # ignore the GPU
python main.py --year 2019 --model results/year_2019/models/distilbert_final
```

**Memory profile** (from a RAM budget: half the total RAM, or 75% of the free
RAM if that is less)

| Profile | RAM budget | Machine | What changes |
|---|---|---|---|
| `full` | ≥ 7 GB | 16 GB+ | nothing: the settings used for all results so far |
| `standard` | 4–7 GB | ~12 GB | BERTopic fitted on 25k reviews, the rest assigned; lean UMAP |
| `low` | < 4 GB | 8 GB | as standard with a 15k fit, 2 BERTopic stability runs, 2 LDA workers, LDA tests K = 5, 8, … 20 |

The sample, cleaning and DistilBERT training are identical in every profile,
so sentiment results compare across machines. Only the topic models are
approximated in `standard`/`low`.

**Compute device**: NVIDIA GPU (`cuda`), Apple-silicon GPU (`mps`) or CPU.
GPUs under 6 GB train with batch 8 × 2 accumulation steps (under 4 GB: 4 × 4),
the same effective batch of 16. On a CPU, full fine-tuning would take hours, so
it trains on 8,000 reviews for one epoch at 128 tokens; or train once on a GPU
machine and copy `results/…/models/distilbert_final` (~255 MB, saved after
every training run) to the CPU machine and pass `--model`.

**Measured on 2019** (50k reviews, same laptop; `low` runs capped at 4 GB by a
watchdog that kills the run above the limit, standing in for an 8 GB machine)

| Run | Peak RAM | Time | DistilBERT F1 | ROC-AUC |
|---|---|---|---|---|
| Before (old code), GPU | 6.2 GB | 25.4 min | 0.883 | 0.975 |
| `full`, GPU | **4.5 GB** | 24.4 min | 0.884 | 0.977 |
| `low`, GPU | **3.6 GB** | 19.5 min | 0.879 | 0.975 |
| `low`, CPU only (trains on 8k reviews) | **3.5 GB** | 41.2 min | 0.818 | 0.949 |
| `low`, CPU only, reusing the GPU-trained model | **2.2 GB** | 31.8 min | 0.884 | 0.977 |
| `split_by_year.py --low-memory` | **1.5 GB** (was 4.8) | 1.5 min | same 21,747,371 rows | |

- The `full` saving needs no trade-off: LDA worker processes each loaded
  PyTorch (0.64 GB) only because sklearn copies the parent's warning filters
  to its workers and one filter refers to a PyTorch warning class.
  `hardware.lean_workers()` passes only Python's built-in filters, so a worker
  now costs 0.15 GB. LDA and BERTopic topics and all scores are unchanged.
- `low` vs `full` DistilBERT F1 (0.879 vs 0.884) is run-to-run training
  variation: training is identical in both profiles.
- CPU-only training loses accuracy (F1 0.818) but still beats VADER (0.678)
  by a wide margin. Reusing a GPU-trained model loses nothing: same F1 as on
  the GPU, scoring 50k reviews in 15 min on 8 CPU cores.
- BERTopic in `low` (fitted on 15k): 137 topics, 41% outliers, C_v 0.649 vs
  142 topics, 37% outliers, C_v 0.676 in `full`. The minimum topic size scales
  with the subset (50 → 15); a fixed 50 had merged them into 52 topics.
- `split_by_year.py` switches to 16 MB blocks and 50k-row buffers when the RAM
  budget is under 7 GB (or with `--low-memory`).
- Not tested here: Apple `mps` and a real 8 GB machine (the 4 GB watchdog
  stands in for one). The OS and other apps need the rest of the RAM.

---

## Yearly data and extra noise checks (preprocessing v3)

**Yearly files** (`split_by_year.py`, run once)
- Splits the 8 GB / 21.7M-row CSV by the year each review was written into
  compressed Parquet: `data/yearly/year=2019/lang=english/part-000.parquet`
  (and `lang=other`), 2.8 GB in total, with row counts in `manifest.json`.
  Takes ~2 min and peaks at ~4.8 GB RAM (1.5 GB with `--low-memory`, chosen
  automatically on machines with less RAM). All rows are kept (checked against the
  CSV's own index), and parsing matches pandas exactly.
- `python main.py --year 2019` reads only that year's English file (184 MB for
  2019). Building a 50k sample: **145 s from the CSV → 5.6 s from the yearly
  file**. Modelling time is unchanged: a year still gives a 50k sample.
- Outputs go to `results/year_<YEAR>/`, so years never overwrite each other.
- `python run_years.py [years…]` runs years one after another, each in its own
  process, and writes `results/yearly_summary.csv` (F1, accuracy, AUC, noise,
  time, peak RAM per year). `--collect` rebuilds it from the logs.
- Small years can't fill 50k: the sampler then keeps as many genres as still
  give `MIN_SAMPLE_SIZE` (5,000) reviews, equal per genre. 2011 supports only
  one genre; 2010 (440 usable reviews) is skipped.
- A run warns when its test set has fewer than `MIN_TEST_NEGATIVES` (50)
  "not recommended" reviews: macro F1 is then meaningless. 2011–2013 hit this
  (29, 2 and 48 negatives; 2012's model called every review positive).
- Results, 2014–2021: DistilBERT macro F1 0.80–0.89 and ROC-AUC 0.96–0.98 every
  year; VADER F1 0.51–0.71. Lower-F1 years (2014, 2016) have the fewest
  negative reviews, not weaker classification: their accuracy is the highest.

**More noise checks** (`text_cleaning.py`, flagged, not deleted)
- `non_english_latin`: Spanish, Portuguese, German, French, … tagged "english".
  Flagged when another language has ≥ 3 common function words and more than
  2× as many as English (NLTK stopword lists for 14 languages). Every sampled
  hit was genuinely non-English; English "Pros + … Cons -" lists pass.
- `keyboard_mash`: ≥ 30% of tokens look like mashing ("gdfgdfgd", "efe1f65").
- `duplicate_copy`: identical text seen earlier in the sample; the first copy
  is kept. (The authenticity screen still sees every copy.)
- On the 50k all-years sample this raises flagged reviews from 159 to 282
  (0.56%); 2019: 305 (0.61%).
- New authenticity flag `flag_self_promotion` (links to a video, stream,
  Discord or curator page, 0.39%). Not noise: these reviews are usually genuine.

---

## Noise reduction & speed (preprocessing v2)

**Noise reduction** (`text_cleaning.py`)
- The old Stream B regex destroyed signal: `10/10` → `10 10`, `don’t` → `don t`,
  Unicode "fancy" text deleted, and Steam checkbox templates lost *which* box
  was ticked. The new cleaner keeps ratings, negations, emoticons and case. It
  drops unticked template options, strips BBCode, ASCII/braille art and links,
  removes struck-out (retracted) text, and collapses spam ("!!!!!!", "yes yes yes…").
- Reviews with no usable English text (Cyrillic tagged "english", pure ASCII art,
  repetition spam) are **flagged, not deleted** (`is_noise`, `noise_reason`). They
  are left out of DistilBERT training, VADER tuning, headline metrics and
  divergence rates, but kept for the authenticity screen.
- **Head+tail truncation:** reviews over 256 tokens keep their opening *and*
  ending, because the verdict is often last.
- `sentiment_metrics.csv` now has a `subset` column: `clean` (headline) and `all`.

**Speed**
- Inference sorts reviews by length so batches barely pad, uses fp16 autocast,
  and runs **once** (the test set used to be scored a second time).
- VADER scores each review once (tuning reuses the scores).
- Training batches reviews of similar length together (`LengthGroupedSampler`).
- Cleaning changes rebuild only the preprocessed cache (`PREPROCESS_VERSION`),
  never the CSV pass.

**Memory** (target: runs on a 16 GB machine)
- `N_JOBS = 4` in `config.py` caps parallel worker processes. Each worker holds
  its own copy of the data: with one per core (16) the LDA step alone used
  ~11 GB, with 4 it uses ~3.7 GB. Use 2 on an 8 GB machine (untested).
- Topic coherence is scored in one process (`COHERENCE_PROCESSES = 1` in
  `topic_modelling.py`): gensim's default started a new process per core for
  every score, about 10 minutes per LDA topic count inside the pipeline.
- Inference batches are capped by tokens (`PREDICT_MAX_TOKENS`), not by number
  of reviews: GPU memory peaks at ~1 GB. Do **not** add
  `torch.cuda.empty_cache()` after training: on Windows it made later large
  batches ~5× slower.
- Every step now logs its time and peak RAM (`memlog.py`, needs `psutil`), with
  a summary table at the end of the run.

**Measured** (50k reviews, RTX 5070 Laptop, 32 GB RAM, retrained model):

| | Before | After |
|---|---|---|
| Full run | 3 h+ (projected; stopped during LDA) | 26 min |
| Peak RAM | 38.7 GB when stopped | 6.3 GB |
| Scoring 50k reviews | 98 s × 2 passes | 25 s, one pass |
| Test macro-F1 (all 9,743) | 0.891 | 0.899 |
| F1, longest 20% of reviews | 0.863 | 0.890 |

---

## What changed from the original version

**Crash and correctness fixes**
- **Memory-safe loading.** `preprocessing.py` streams the ~8 GB / 21.7M-row CSV in
  chunks and caps the working set at `POOL_CAP`, instead of loading it all at
  once (the original out-of-memory crash).
- **Fixed a silent VADER bug** in `main.py` that evaluated VADER against the
  wrong rows (a `df.loc[...]` lookup against a reset index). All VADER metrics
  are now correct.
- **Fixed the genre sampler**, which could request a larger sample than a genre
  contained (`ValueError: Cannot take a larger sample than population`).
- **Fixed a gensim crash** in BERTopic coherence — topic words are filtered to
  the Stream A dictionary before scoring (`unable to interpret topic...`).
- **Version pin:** `transformers>=4.46`. Earlier versions lack `eval_strategy`
  and `processing_class` and will raise `TypeError` during training setup.

**Speed**
- **Caching** of the sampled and preprocessed data (the single biggest win).
- `MAX_SEQ_LEN` 512 → **256**, roughly halving training and inference time.
- **fp16** mixed precision on GPU; **early stopping** when macro-F1 plateaus.
- BERTopic embeds the corpus **once** and reuses it across all runs.
- `calculate_probabilities=False` in BERTopic (was the main slow/OOM culprit).

**New analysis**
- **ROC-AUC and Precision-Recall curves** comparing VADER and DistilBERT
  without depending on any chosen cut-off.
- **Review authenticity screening** based on observable provenance
  (duplicate text, playtime mismatch, free copies) — see below.
- **Readable figures** with plain-English axis labels for non-technical readers.

**Config change to be aware of**
- `ENGLISH_ONLY` now defaults to **`True`** (was `False`). VADER and
  `distilbert-base-uncased` are English models, and the proposal describes an
  English corpus. This changes sample composition — state it in your
  methodology.

---

## Caching (important)

Reading and filtering the CSV (~2.5 min) or a yearly file (~6 s) produces **the
same result every time** for a given config. So it is cached.

- Run 1: reads the CSV, writes `./cache/sample_<key>.pkl` and
  `./cache/preprocessed_<key>.pkl`
- Run 2+: loads those in seconds (look for `[CACHE] Loaded ...`)

The cache key is a hash of `SAMPLE_SIZE`, `MIN_REVIEW_LEN`, `ENGLISH_ONLY`,
`POOL_CAP`, `RANDOM_STATE` and `YEAR` (the cleaned-text cache also includes
`PREPROCESS_VERSION`). **Change any of them and the cache rebuilds
automatically** — a stale cache cannot silently feed wrong data into results.

Force a fresh read by deleting `./cache/` or setting `USE_CACHE = False`.

---

## Prerequisites
- An NVIDIA GPU is fastest (verify: `nvidia-smi`), but not required: a
  CPU-only or Mac machine with 8 GB RAM works too (see *Running on other
  machines*).
- Python 3.11 or newer (tested on 3.13)
- VS Code with the Python extension
- A free Kaggle account
- ~15 GB free disk (3 GB download + 8 GB extracted + cache + model checkpoint)

---

## Step 1 — Create a virtual environment

```bash
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```
In VS Code: `Ctrl+Shift+P` → "Python: Select Interpreter" → the one in `./venv`.

> Keep the venv **inside the project folder**. A venv on a system path can lead
> to editing one copy of a file while Python imports another.

---

## Step 2 — Install PyTorch FIRST (before requirements.txt)

NVIDIA GPU: check your CUDA version (top-right of `nvidia-smi` output), then get
the exact command from https://pytorch.org/get-started/locally/. Example for
CUDA 12.1:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

No NVIDIA GPU: `pip install torch --index-url https://download.pytorch.org/whl/cpu`
(Windows/Linux) or `pip install torch` (Mac), then skip `check_gpu.py` and run
`python hardware.py` to see the settings the pipeline will use.

**Verify before continuing:**
```bash
python check_gpu.py
```
On a GPU machine, do not proceed until this prints `CUDA available: True`:
otherwise the pipeline falls back to the slower CPU settings.

> Never let a later `pip install` upgrade `torch` — it can silently replace your
> CUDA build with the CPU build. Re-run `check_gpu.py` if you install anything.

---

## Step 3 — Install remaining dependencies

```bash
pip install -r requirements.txt
```
Requires `transformers>=4.46` and `sentence-transformers`.

---

## Step 4 — Kaggle API credentials

1. https://www.kaggle.com/settings → "Create New Token" → downloads `kaggle.json`
2. Place it:
   - **Windows:** `C:\Users\<YourUsername>\.kaggle\kaggle.json`
   - **macOS/Linux:** `~/.kaggle/kaggle.json` (then `chmod 600`)

---

## Step 5 — Download the datasets

```bash
python download_data.py
```
Pulls both Kaggle datasets into `./data/`.

---

## Step 6 — Run the pipeline

```bash
python split_by_year.py      # once
python main.py --year 2019   # outputs in ./results/year_2019/
python main.py               # full CSV, outputs in ./results/
```

**Timings** (RTX 5070 Laptop, 50k sample): ~25 min per run, of which LDA ~15
min, DistilBERT training ~6 min and BERTopic ~3 min. Data loading: ~2.5 min
from the CSV, ~6 s from a yearly file, seconds from cache. On CPU, add hours.

---

## Outputs

`results/figures/` — 11 figures
| File | Shows |
|---|---|
| `vader_threshold_tuning.png` | VADER cut-off sweep vs agreement with thumbs |
| `vader_cm.png`, `distilbert_cm.png` | Confusion matrices (counts + row %) |
| `roc_curves.png` | ROC + AUC, VADER vs DistilBERT (cut-off independent) |
| `precision_recall_curves.png` | PR curves + naive baseline (82% positive) |
| `lda_k_selection.png` | Coherence vs number of topics K |
| `coherence_comparison.png` | LDA vs BERTopic coherence + stability |
| `divergence_heatmap.png` | Divergence by genre × topic (top topics only) |
| `divergence_by_genre.png` | Divergence per genre with sample sizes |
| `authenticity_flags.png` | Reviews per provenance flag |
| `bot_detection_features.png` | Feature distributions, flagged vs typical |

`results/tables/` — 8 CSVs including `sentiment_metrics.csv`,
`ranking_metrics.csv` (ROC-AUC / average precision), `divergence_by_genre.csv`,
`authenticity_flags.csv`, `lda_top_words.csv`, `bertopic_top_words.csv`.

`results/annotated_reviews.csv` — every review with all model outputs, topic
assignments, divergence flags and authenticity flags. **This is the raw evidence
for any claim in Chapter 4.**

Re-running overwrites all of these under the same filenames. If a run crashes
partway, some files will be from this run and some from the last — rename
`results/` first if you want that guaranteed impossible.

---

## Review authenticity screening — read this before writing it up

This module does **not** identify bots. The dataset has no ground-truth labels
for inauthentic reviews, so nothing here is a validated bot classifier. It
reports two clearly separated things:

1. **Provenance flags** (rule-based, observable facts): duplicated text, a long
   review written at near-zero playtime, a free review copy, a review the
   community voted mostly "funny". Each is counted separately in
   `authenticity_flags.csv`.
2. **Behavioural anomaly score** (Isolation Forest). Note that
   `contamination=0.05` flags 5% **by construction** — that is not a discovery
   that 5% are fake. On Steam, "unusual" is often genuine copypasta or ASCII art.

Duplicate detection deliberately separates *copypasta across many games*
(usually a real human meme) from *text repeated on a single game* (the pattern
consistent with manipulation). Conflating them would badly overstate fraud.

**Defensible:** "X% of reviews carried at least one authenticity concern flag."
**Not defensible:** "The model identified X% of reviews as bot-generated."

---

## Key settings in `config.py`

| Setting | Default | Effect |
|---|---|---|
| `USE_CACHE` | `True` | Reuse cached data; the big runtime saver |
| `ENGLISH_ONLY` | `True` | Keep only English reviews |
| `SAMPLE_SIZE` | `50_000` | Reviews analysed, split evenly across genres |
| `POOL_CAP` | `400_000` | Bounds peak RAM during the CSV read |
| `MAX_SEQ_LEN` | `256` | Tokens per review; 512 is slower, ~same accuracy |
| `PROFILE` | `"auto"` | Memory profile: `full`, `standard`, `low` (or `--profile`) |
| `DEVICE` | `"auto"` | `cuda`, `mps` or `cpu` (or `--device`) |
| `BATCH_SIZE` | `16` | Set from GPU memory: 8 × 2 or 4 × 4 accumulation on small GPUs |
| `CPU_TRAIN_MAX_REVIEWS` | `8_000` | Training cap on CPU-only machines (`CPU_EPOCHS` 1, `CPU_MAX_SEQ_LEN` 128) |
| `PRETRAINED_MODEL_DIR` | `None` | Reuse a fine-tuned model (or `--model`) |
| `EPOCHS` | `3` | With early stopping, may finish sooner |
| `LDA_K_STEP` | `1` | Set `2` to halve LDA sweep time |
| `HEATMAP_TOP_N_TOPICS` | `15` | Topics shown in the heatmap |
| `HEATMAP_MIN_CELL_COUNT` | `30` | Blank cells below this many reviews |

---

## Project Structure

```
steam_project/
├── venv/                    # virtual environment
├── data/                    # downloaded Kaggle datasets
├── cache/                   # cached sampled/preprocessed data (safe to delete)
├── results/
│   ├── figures/  tables/  models/
├── check_gpu.py             # verifies NVIDIA GPU setup (optional on CPU/Mac)
├── hardware.py              # detects RAM/GPU, picks memory profile + device
├── download_data.py         # pulls datasets from Kaggle API
├── split_by_year.py         # once: CSV -> yearly Parquet files
├── config.py                # all settings in one place
├── preprocessing.py         # chunked loading, caching, Stream A/B cleaning
├── text_cleaning.py         # normalisation, noise flags, head+tail truncation
├── sentiment.py             # VADER + DistilBERT (+ positive-class probs)
├── topic_modelling.py       # LDA + BERTopic (shared embeddings)
├── divergence.py            # sentiment-vs-label divergence analysis
├── bot_detection.py         # authenticity screening (provenance + anomaly)
├── evaluation.py            # metrics, ROC/PR, all figures
├── memlog.py                # per-step time and peak RAM
├── main.py                  # orchestrates the full pipeline
├── run_years.py             # runs main.py once per year + summary table
└── requirements.txt
```

---

## Known issues / still to address

Documented honestly so they aren't discovered late:

- **VADER neutral band collapses.** If threshold tuning selects `0.00`, the
  neutral category becomes zero-width and no review is ever labelled neutral —
  so `vader_neutral` is all zeros and `vader_divergence` reduces to a plain
  mismatch. The methodology specifies a fixed 0.05 band; consider decoupling the
  binary cut-off from the neutral band.
- **Topic-model handoff.** The methodology says the higher-coherence model
  advances to divergence analysis, but the code uses `bertopic_topic`
  regardless. LDA has been scoring higher.
- **Coherence comparison is confounded.** BERTopic's words are scored against
  the Stream A dictionary, which penalises it. Do not claim LDA produces more
  coherent topics without addressing this.
- **Genre list drifts** from the six named in the methodology, because the
  sampler keeps whatever survives the join and size threshold.
- **Divergence is computed on the full corpus**, including reviews DistilBERT
  trained on, so it is slightly optimistic there.

---

## Troubleshooting

**`TypeError: ... unexpected keyword argument 'tokenizer'` / `'evaluation_strategy'`**
Your `transformers` is a version that renamed these. Run
`pip install --upgrade "transformers>=4.46"`. If the error persists *unchanged*
after editing, Python is importing a different copy of the file than the one you
edited — check with `findstr /n "tokenizer=" sentiment.py`.

**Training extremely slow / progress bar shows a huge ETA (hours)**
You are on CPU. Confirm with `python check_gpu.py`. The bar shows
`step/total [elapsed<remaining, it/s]`; on a GPU expect 5–12 it/s, on CPU ~0.03.
Fix the runtime, or set `EPOCHS = 2` and reduce `SAMPLE_SIZE` for a tolerable
CPU run.

**Empty "Epoch / Training Loss" table**
Normal. That table fills in one row per epoch; watch the tqdm bar underneath.

**`MISSING: classifier.weight` in the load report**
Normal and expected. You are attaching a fresh classification head to base
DistilBERT; those weights are meant to be newly initialised and then trained.

**CUDA out of memory during fine-tuning**
Reduce `BATCH_SIZE` to 8 or 4 in `config.py`.

**Out of memory while loading data**
Lower `POOL_CAP` (e.g. `200_000`) and/or `SAMPLE_SIZE`. The reader is chunked,
so `POOL_CAP` is what bounds peak RAM.

**`ValueError: Cannot take a larger sample than population`**
Fixed in this version. If it recurs, lower `SAMPLE_SIZE` or raise `POOL_CAP`.

**`ValueError: unable to interpret topic as either a list of tokens or ids`**
Fixed in this version (vocab filter in `topic_modelling.py`). If it recurs, the
file on disk is an older copy.

**BERTopic seems frozen**
Confirm `calculate_probabilities=False` in `topic_modelling.py`. The
`Embedding corpus once...` step can sit for several minutes on CPU before the
progress bar appears. Reduce `BERTOPIC_RUN_SIZE` if stability runs are slow.

**Kaggle API "403 Forbidden"**
Visit the dataset page in a browser once and click "Download" to accept the
terms, then the API will work.

**`ModuleNotFoundError`**
Confirm the venv is active (`(venv)` in your prompt), then re-run
`pip install -r requirements.txt`.
