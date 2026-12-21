"""
preprocessing.py — Data loading, genre merging, sampling, the two-stream text
cleaning pipeline (Stream A for LDA/VADER, Stream B for DistilBERT/BERTopic),
and per-review metadata carry-through for richer bot detection / legitimacy.

MEMORY NOTE
-----------
The reviews CSV (~8 GB / ~21.7M rows) is streamed in chunks and filtered per
chunk; the working set is capped at config.POOL_CAP rows so peak RAM stays flat.

METADATA NOTE
-------------
The najzeko file is a flattened export, so column spellings can vary. We read
the header first and keep only the metadata columns that actually exist (trying
a few known spellings), so a name mismatch is skipped rather than crashing.
"""

import hashlib
import os
import re

import nltk
import pandas as pd
import pyarrow.parquet as pq
from gensim.utils import simple_preprocess
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

import config
import text_cleaning

# Download NLTK resources once
for resource in ("stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

_stop_words = set(stopwords.words("english")) - config.GAMING_TERMS
_lemmatizer = WordNetLemmatizer()

# Optional per-review metadata to carry through IF present in the CSV header.
# Several spellings are listed; whichever exists is used. These feed the
# enriched bot detector (this step) and the legitimacy score (a later step).
_DESIRED_METADATA = [
    "votes_funny",
    "votes_helpful", "votes_up",
    "weighted_vote_score",
    "received_for_free",
    "steam_purchase",
    "written_during_early_access",
    "author.playtime_forever", "playtime_forever",
    "author.playtime_at_review", "playtime_at_review",
    "timestamp_created", "unix_timestamp_created",
    # used by the noise checks (author-level duplicates, throwaway accounts)
    "review_id", "author.steamid", "author.num_reviews",
    "author.num_games_owned", "timestamp_updated",
]


def _cache_key() -> str:
    """
    Fingerprint of every setting that changes the sampled data. If any of these
    change, the key changes and the cache rebuilds automatically — so a stale
    cache can never silently feed wrong data into the pipeline.
    """
    parts = [
        config.SAMPLE_SIZE, config.MIN_REVIEW_LEN, config.ENGLISH_ONLY,
        config.RANDOM_STATE, config.POOL_CAP,
    ]
    if config.YEAR is not None:
        # only added when set, so the existing full-CSV cache stays valid
        parts.append(f"year={config.YEAR}")
    raw = "|".join(str(p) for p in parts)
    return hashlib.md5(raw.encode()).hexdigest()[:10]


def _cache_path(stage: str) -> str:
    key = _cache_key()
    if stage == "preprocessed":
        # cleaning changes must not reuse old cleaned text, but must NOT force
        # the CSV re-read either — so only this stage gets the version
        key += f"_v{config.PREPROCESS_VERSION}"
    return os.path.join(config.CACHE_DIR, f"{stage}_{key}.pkl")


def _load_cache(stage: str):
    path = _cache_path(stage)
    if config.USE_CACHE and os.path.exists(path):
        try:
            df = pd.read_pickle(path)
            print(f"[CACHE] Loaded {stage} from {path} ({len(df):,} rows) "
                  f"— skipping the slow CSV pass")
            return df
        except Exception as e:
            print(f"[CACHE] Could not read {path} ({e}); rebuilding.")
    return None


def _save_cache(df: pd.DataFrame, stage: str):
    if not config.USE_CACHE:
        return
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    path = _cache_path(stage)
    try:
        df.to_pickle(path)
        print(f"[CACHE] Saved {stage} to {path} — later runs will reuse this")
    except Exception as e:
        print(f"[CACHE] Could not write {path} ({e}); continuing without cache.")


def _coerce_recommended(s: pd.Series) -> pd.Series:
    """Handle 'recommended' whether it arrives as bool (najzeko default) or text."""
    if s.dtype == bool:
        return s.astype("int8")
    return s.map(
        {True: 1, False: 0, "True": 1, "False": 0, "true": 1, "false": 0}
    ).astype("Int8")


def _year_files() -> list:
    """Parquet files for config.YEAR (English only, or all languages)."""
    langs = ["english"] if config.ENGLISH_ONLY else ["english", "other"]
    files = [
        os.path.join(config.YEARLY_DIR, f"year={config.YEAR}", f"lang={lang}",
                     "part-000.parquet")
        for lang in langs
    ]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        raise FileNotFoundError(
            f"No yearly data for YEAR={config.YEAR} in {config.YEARLY_DIR}. "
            f"Run `python split_by_year.py` once, or set YEAR = None."
        )
    return files


def _source_columns() -> list:
    if config.YEAR is None:
        return pd.read_csv(config.REVIEWS_PATH, nrows=0).columns.tolist()
    return pq.ParquetFile(_year_files()[0]).schema_arrow.names


def _iter_review_chunks(usecols: list):
    """
    Yield DataFrame chunks of the raw reviews, READ_CHUNK rows at a time,
    from the yearly Parquet files (config.YEAR set) or the full CSV (None).
    Either way only `usecols` are read and memory stays bounded.
    """
    if config.YEAR is None:
        yield from pd.read_csv(
            config.REVIEWS_PATH,
            usecols=usecols,
            chunksize=config.READ_CHUNK,
            engine="c",
            dtype={"review": "string", "app_name": "string"},
            on_bad_lines="skip",
        )
        return
    for path in _year_files():
        pf = pq.ParquetFile(path)
        cols = [c for c in usecols if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=config.READ_CHUNK, columns=cols):
            yield batch.to_pandas()


def load_merge_and_sample() -> pd.DataFrame:
    """
    Stream the reviews file in chunks, attach genre, filter short/low-signal
    reviews, carry through available metadata, then draw an equal stratified
    sample per genre. Memory-bounded.
    """
    cached = _load_cache("sample")
    if cached is not None:
        return cached

    # --- small genre file first: build a name -> genre lookup dict -----------
    print("Loading game metadata for genre lookup...")
    games = pd.read_csv(config.GAMES_PATH, usecols=["name", "genres"]).dropna()
    games["genre"] = games["genres"].str.split(";").str[0].str.strip()
    genre_map = dict(zip(games["name"], games["genre"]))
    del games

    # --- detect which metadata columns actually exist in the CSV header ------
    header = _source_columns()
    available_meta = [c for c in _DESIRED_METADATA if c in header]
    print(f"[META] Found {len(available_meta)} metadata column(s): "
          f"{available_meta if available_meta else 'none'}")

    base_cols = ["app_name", "review", "recommended"]
    if config.ENGLISH_ONLY:
        base_cols.append("language")
    usecols = base_cols + available_meta
    keep_cols = ["app_name", "review", "recommended", "genre"] + available_meta

    source = (f"yearly Parquet, YEAR={config.YEAR}" if config.YEAR is not None
              else "full CSV")
    print(f"Streaming reviews in {config.READ_CHUNK:,}-row chunks from {source}"
          f"{' | English only' if config.ENGLISH_ONLY else ''}...")

    pool, pool_rows = [], 0
    n_raw = n_genre = n_len = 0

    for chunk in _iter_review_chunks(usecols):
        n_raw += len(chunk)
        chunk = chunk.dropna(subset=["review", "recommended", "app_name"])

        if config.ENGLISH_ONLY:
            chunk = chunk[chunk["language"] == "english"].drop(columns="language")

        chunk["recommended"] = _coerce_recommended(chunk["recommended"])
        chunk = chunk.dropna(subset=["recommended"])
        chunk["recommended"] = chunk["recommended"].astype("int8")

        chunk["genre"] = chunk["app_name"].map(genre_map)
        chunk = chunk.dropna(subset=["genre"])
        n_genre += len(chunk)

        tok_len = chunk["review"].str.split().str.len()
        chunk = chunk[tok_len >= config.MIN_REVIEW_LEN]
        n_len += len(chunk)

        if len(chunk):
            pool.append(chunk[keep_cols])
            pool_rows += len(chunk)

        if pool_rows > config.POOL_CAP:
            pool = [pd.concat(pool, ignore_index=True)
                      .sample(config.POOL_CAP, random_state=config.RANDOM_STATE)]
            pool_rows = config.POOL_CAP

    full = pd.concat(pool, ignore_index=True)
    del pool

    print(f"After genre merge: {n_genre:,} reviews, {full['genre'].nunique()} genres")
    if n_genre:
        removed = n_genre - n_len
        print(f"[FILTER] Removed {removed:,} reviews under "
              f"{config.MIN_REVIEW_LEN} tokens ({removed / n_genre * 100:.1f}%)")

    # --- equal stratified sample per genre (robust target selection) ---------
    genre_counts = full[config.GENRE_COL].value_counts()
    ranked = genre_counts.sort_values(ascending=False)
    valid_genres, target_per_genre = [], 0
    for k in range(len(ranked), 0, -1):
        kept = ranked.iloc[:k]
        candidate_target = config.SAMPLE_SIZE // k
        if kept.min() >= candidate_target:
            valid_genres = kept.index.tolist()
            target_per_genre = candidate_target
            break

    if not valid_genres:
        # A small year (e.g. 2011) can't fill SAMPLE_SIZE. Use an equal-per-genre
        # sample (k genres x the k-th largest count) with AS MANY GENRES as still
        # gives MIN_SAMPLE_SIZE reviews; maximising the total alone picked one
        # genre, which makes genre comparisons meaningless.
        totals = [(k * int(ranked.iloc[k - 1]), k) for k in range(1, len(ranked) + 1)]
        enough = [(t, k) for t, k in totals if t >= config.MIN_SAMPLE_SIZE]
        best_total, best_k = max(enough, key=lambda x: x[1]) if enough else max(totals)
        if best_total < config.MIN_SAMPLE_SIZE:
            raise ValueError(
                f"Only {best_total:,} usable reviews (balanced across genres) for "
                f"{'YEAR=' + str(config.YEAR) if config.YEAR else 'this data'}; "
                f"need at least MIN_SAMPLE_SIZE={config.MIN_SAMPLE_SIZE:,}."
            )
        valid_genres = ranked.index[:best_k].tolist()
        target_per_genre = int(ranked.iloc[best_k - 1])
        print(f"[SAMPLE] Not enough reviews for {config.SAMPLE_SIZE:,}; using the "
              f"largest balanced sample: {best_total:,}")

    full = full[full[config.GENRE_COL].isin(valid_genres)]
    samples = [
        full[full[config.GENRE_COL] == g].sample(
            n=target_per_genre, random_state=config.RANDOM_STATE
        )
        for g in valid_genres
    ]
    result = pd.concat(samples).reset_index(drop=True)

    # plain str for text/label cols; metadata left as-is (numeric/bool)
    for col in ("app_name", "review", "genre"):
        result[col] = result[col].astype(str)

    print(f"[SAMPLE] {len(result):,} reviews | {len(valid_genres)} genres × "
          f"{target_per_genre:,} each")
    _save_cache(result, "sample")
    return result


def stream_a(text: str) -> str:
    """Stream A — LDA. Normalise, lowercase, strip non-alpha, drop stops, lemmatise."""
    # normalising first stops BBCode tag names ("h1", "list"), ASCII art and
    # unticked template options from becoming LDA vocabulary
    text = text_cleaning.normalize_review(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    tokens = simple_preprocess(text, deacc=True)
    tokens = [
        _lemmatizer.lemmatize(t)
        for t in tokens
        if t not in _stop_words and len(t) > 2
    ]
    return " ".join(tokens)


def stream_b(text: str) -> str:
    """Stream B — DistilBERT/BERTopic/VADER. Normalise only; keep case/punctuation,
    ratings ("8/10"), emoticons and negations. See text_cleaning.py."""
    return text_cleaning.clean_for_transformer(text)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Apply both preprocessing streams and flag noise (cached)."""
    cached = _load_cache("preprocessed")
    if cached is not None:
        return cached

    print("Running Stream A (LDA)...")
    df["clean_text"] = df[config.TEXT_COL].apply(stream_a)
    print("Running Stream B (DistilBERT/BERTopic/VADER)...")
    df["bert_text"] = df[config.TEXT_COL].apply(stream_b)

    df["noise_reason"] = [
        text_cleaning.noise_reason(raw, clean)
        for raw, clean in zip(df[config.TEXT_COL], df["bert_text"])
    ]
    if config.NOISE_DROP_DUPLICATE_COPIES:
        # The same text posted again (copypasta, memes, reposts) adds no new
        # information and can land in both train and test. Keep the first
        # copy; flag later ones. The authenticity screen still sees all of them.
        norm = (df["bert_text"].str.lower()
                .str.replace(r"[^a-z0-9 ]", "", regex=True)
                .str.replace(r"\s+", " ", regex=True).str.strip())
        is_copy = norm.duplicated(keep="first") & (df["noise_reason"] == "")
        df.loc[is_copy, "noise_reason"] = "duplicate_copy"
    df["is_noise"] = (df["noise_reason"] != "").astype("int8")
    n_noise = int(df["is_noise"].sum())
    print(f"[NOISE] {n_noise:,} reviews ({n_noise / len(df) * 100:.2f}%) have no "
          f"reliable text sentiment — kept, but excluded from training/metrics:")
    for reason, n in df.loc[df["is_noise"] == 1, "noise_reason"].value_counts().items():
        print(f"   {reason}: {n:,}")

    _save_cache(df, "preprocessed")
    return df