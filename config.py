"""
config.py — All pipeline settings in one place.

Edit values here rather than hunting through other files.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────
DATA_DIR   = "./data"
REVIEWS_PATH = os.path.join(DATA_DIR, "steam_reviews.csv")
GAMES_PATH   = os.path.join(DATA_DIR, "steam.csv")

CACHE_DIR = "./cache"      # cached intermediate data (see USE_CACHE below)

# ── Yearly data (run `python split_by_year.py` once) ───────────────────
# The 8 GB CSV split into compressed Parquet files, one folder per year the
# review was written. YEAR = 2019 analyses only 2019's reviews and reads only
# that year's file; YEAR = None uses the full CSV as before.
# Or leave this alone and run:  python main.py --year 2019
# Each year's outputs go to their own folder (results/year_2019/), so runs
# for different years never overwrite each other.
YEARLY_DIR = os.path.join(DATA_DIR, "yearly")
YEAR = None

BASE_OUT_DIR = "./results"


def _output_dirs(year):
    out = BASE_OUT_DIR if year is None else os.path.join(BASE_OUT_DIR, f"year_{year}")
    return (out, os.path.join(out, "figures"), os.path.join(out, "tables"),
            os.path.join(out, "models"))


OUT_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR = _output_dirs(YEAR)


def set_year(year):
    """Switch the whole pipeline to one year (or None for the full CSV)."""
    global YEAR, OUT_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR
    YEAR = year
    OUT_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR = _output_dirs(year)

# ── Column names in the raw data ─────────────────────────────────────────
TEXT_COL  = "review"
LABEL_COL = "recommended"
GENRE_COL = "genre"
GAME_COL  = "app_name"

# ── Caching (BIG runtime win) ──────────────────────────────────────────
# Reading + filtering the 21.7M-row CSV takes ~2.5 min (a yearly file ~6 s) and gives the SAME
# result every run for a given config. With caching on, run 1 writes the
# sampled/preprocessed data to CACHE_DIR; every later run loads it in seconds.
# The cache key includes the sampling settings, so changing SAMPLE_SIZE,
# MIN_REVIEW_LEN, ENGLISH_ONLY, POOL_CAP or RANDOM_STATE automatically
# rebuilds it. Set False (or delete ./cache) to force a fresh read.
USE_CACHE = True

# ── Sampling ───────────────────────────────────────────────────────────
SAMPLE_SIZE    = 50_000
MIN_SAMPLE_SIZE = 5_000      # a year with fewer usable reviews is skipped:
                             # too few to train and test DistilBERT reliably
MIN_TEST_NEGATIVES = 50      # fewer "not recommended" test reviews than this:
                             # F1 is printed with a warning and charts leave the
                             # year out (2012's test set had just 2)
MIN_REVIEW_LEN = 15          # tokens; filters out low-signal short reviews
RANDOM_STATE   = 42

# ── Memory-safe loading (the reviews CSV is ~8 GB / ~21.7M rows) ────────────
READ_CHUNK   = 200_000       # rows per chunk when streaming the reviews file
POOL_CAP     = 400_000       # max rows held in memory before the final sample
# Keep only English reviews. VADER and distilbert-base-uncased are English
# models, so non-English text adds noise (your low VADER F1 is a symptom).
# Recommended: True. Left False to preserve your original all-language results
# exactly — flip to True and re-run if you want the cleaner English-only corpus.
ENGLISH_ONLY = True

# ── DistilBERT ─────────────────────────────────────────────────────────
MODEL_NAME    = "distilbert-base-uncased"
BATCH_SIZE    = 16           # set automatically from GPU memory (hardware.py)
EPOCHS        = 3
LEARNING_RATE = 2e-5
MAX_SEQ_LEN   = 256          # was 512. Most Steam reviews fit well inside 256
                             # tokens, so this roughly HALVES training and
                             # inference time for negligible accuracy change.
                             # Raise back to 512 if you want the original setting.
EARLY_STOPPING_PATIENCE = 1  # stop if macro-F1 hasn't improved for N evals;
                             # often saves a full epoch with no accuracy cost
# Long reviews: keep the opening AND the ending (where the verdict usually is)
# instead of only the opening. "head" = old behaviour.
TRUNCATION_STRATEGY = "head_tail"   # "head_tail" or "head"
HEAD_FRACTION       = 0.25          # share of the token budget given to the opening
PREDICT_MAX_TOKENS  = 8192          # inference batch = this many tokens (e.g.
                                    # 32 long reviews or ~270 short ones), so GPU
                                    # memory per batch is fixed. Lower on CUDA OOM.

# ── Memory / CPU workers ───────────────────────────────────────────────
# Worker processes for LDA (IsolationForest uses threads). One per core (16)
# used ~11 GB: each worker imported torch, because sklearn hands workers the
# parent's warning filters and one of them is a torch warning class.
# hardware.lean_workers() now strips those, so a worker costs ~0.15 GB instead
# of ~0.64 GB. Set by the memory profile (full 4, standard/low 2).
N_JOBS = 4

# ── Hardware: memory profile and compute device (see hardware.py) ──────
# main.py detects the machine and overwrites the settings below that the
# chosen profile/device controls, so the same code fits a 32 GB GPU laptop and
# an 8 GB CPU-only one. Override on the command line:
#   python main.py --profile low          # or standard / full
#   python main.py --max-ram 3            # pick the profile for a 3 GB budget
#   python main.py --device cpu           # ignore the GPU
#   python main.py --model results/models/distilbert_final   # skip training
PROFILE = "auto"            # "auto", "full", "standard" or "low"
DEVICE = "auto"             # "auto", "cuda", "mps" or "cpu"
GRAD_ACCUM = 1              # gradient accumulation (small GPUs: batch 8 x 2)
BERTOPIC_FIT_SIZE = None    # fit BERTopic on this many reviews, assign the
                            # rest with transform() (None = fit on all)
UMAP_LOW_MEMORY = False     # UMAP's slower, leaner nearest-neighbour search
EMBED_BATCH_SIZE = 64       # sentence-embedding batch for BERTopic
TRAIN_MAX_REVIEWS = None    # cap on DistilBERT training reviews (CPU only)
EVAL_MAX_REVIEWS = None     # cap on the per-epoch validation set (CPU only)
CPU_THREADS = None
# CPU-only fine-tuning: ~40k reviews x 3 epochs would take hours, so CPU runs
# train on a stratified subset with shorter inputs. Prediction still covers
# every review. Raise these if you have time; or reuse a GPU-trained model.
CPU_TRAIN_MAX_REVIEWS = 8_000
CPU_EVAL_MAX_REVIEWS = 3_000
CPU_EPOCHS = 1
CPU_MAX_SEQ_LEN = 128
# A fine-tuned model folder to reuse instead of training (score-only run).
# The pipeline saves one to <results>/models/distilbert_final after training.
PRETRAINED_MODEL_DIR = None

# ── Noise reduction (see text_cleaning.py) ─────────────────────────────
# Bump PREPROCESS_VERSION whenever cleaning logic changes: it is part of the
# preprocessed-cache key, so old cleaned text is never silently reused. The
# slow CSV "sample" cache is unaffected and is still reused.
PREPROCESS_VERSION  = 3
NOISE_MIN_WORDS     = 3      # fewer real words than this after cleaning -> noise
NOISE_MAX_ART_RATIO = 0.30   # share of ASCII/braille-art characters in the raw text
NOISE_MAX_NON_LATIN = 0.30   # share of non-Latin letters (e.g. Cyrillic tagged "english")
NOISE_MIN_FOREIGN_WORDS = 3  # Latin-script non-English (Spanish, German, ...):
NOISE_FOREIGN_RATIO     = 2  #   >= 3 function words of another language AND
                             #   more than 2x as many as English ones
NOISE_MIN_MASH_SHARE = 0.30  # share of keyboard-mash tokens ("gdfgdfgd", "efe1f65")
NOISE_DROP_DUPLICATE_COPIES = True   # identical text seen earlier in the sample:
                                     # keep the first, flag the copies
# Noise-flagged reviews are kept in the data (the authenticity screen needs
# them) but excluded from DistilBERT training, VADER tuning and headline metrics.
EXCLUDE_NOISE_FROM_TRAINING = True

# ── LDA ────────────────────────────────────────────────────────────────
LDA_MIN_K        = 5
LDA_MAX_K        = 20
LDA_K_STEP       = 1         # set to 2 to halve the LDA sweep time
                             # (tests K=5,7,9,... instead of every value)
LDA_MAX_FEATURES = 5_000

# ── BERTopic ───────────────────────────────────────────────────────────
BERT_NGRAM        = (1, 2)
BERT_TOP_WORDS    = 15
BERTOPIC_N_RUNS   = 3         # repeated runs for stability check
BERTOPIC_RUN_SIZE = 10_000    # subsample size per stability run
BERTOPIC_MIN_CLUSTER_SIZE = 50  # reviews per topic (HDBSCAN min_cluster_size)
EMBED_MODEL       = "all-MiniLM-L6-v2"  # embeddings, computed once and reused

# ── Divergence analysis ────────────────────────────────────────────────
DIVERGENCE_CONFIDENCE_THRESHOLD = 0.70

# ── Figure readability ─────────────────────────────────────────────────
# The genre x topic heatmap had ~118 topic columns, making it unreadable and
# dominated by cells holding 1-2 reviews (which render as 0% or 100%).
HEATMAP_TOP_N_TOPICS = 15     # keep only the N highest-volume topics
HEATMAP_MIN_CELL_COUNT = 30   # blank out cells with fewer reviews than this

# ── Review authenticity screening (observable provenance rules) ────────
DUP_COORDINATED_MIN   = 3     # identical text repeated >=N times on ONE game
MIN_PLAUSIBLE_PLAYTIME_MIN = 30    # minutes; "near-zero playtime"
LONG_REVIEW_CHARS     = 400   # chars; a substantial verdict
JOKE_MIN_FUNNY_VOTES  = 5     # minimum funny votes before the ratio is meaningful
JOKE_FUNNY_RATIO      = 0.60  # share of votes that were 'funny' not 'helpful'

# ── Gaming-specific terms protected from stop-word removal ──────────────
GAMING_TERMS = {
    "not", "no", "never", "bug", "crash", "lag", "fps",
    "dlc", "patch", "mod", "pvp", "pve", "loot", "grind",
}


def ensure_dirs():
    """Create all output directories if they don't already exist."""
    for d in (DATA_DIR, CACHE_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR):
        os.makedirs(d, exist_ok=True)