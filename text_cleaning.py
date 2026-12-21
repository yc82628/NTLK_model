"""
text_cleaning.py — Steam-specific noise reduction applied before sentiment.

WHY THIS EXISTS
---------------
Profiling the 50k sample showed the old Stream B regex
(`[^a-zA-Z0-9\\s.,!?\\-']` -> space) was destroying signal as well as noise:

  - "10/10" and "2/10" became "10 10" / "2 10"   (~8.6% of reviews have a rating)
  - curly apostrophes were deleted: "don’t" -> "don t"  (negation damaged)
  - Steam checkbox templates ("☐ Bad ☑ Good ☐ Masterpiece") lost WHICH box was
    ticked, leaving every option as plain text — the opposite of the meaning
  - Unicode "fancy" text (𝐞𝐱𝐜𝐞𝐥𝐥𝐞𝐧𝐭) was deleted entirely
  - BBCode markup left tag names ("h1", "list", "b") as words
  - struck-out text (s̶t̶r̶u̶c̶k̶ or [strike]) — words the author RETRACTED — was kept

And some reviews carry no scorable English text at all (ASCII/braille art,
"yes yes yes ..." spam, Cyrillic text mislabelled as English). Those are
flagged (not deleted) so they can be kept out of training/evaluation while
still being available to the authenticity screen, where they matter.
"""

import re
import unicodedata

import config

# ── character classes ──────────────────────────────────────────────────
_CHECKED = "☑☒✓✔✅🗹"
_UNCHECKED = "☐□🗆"
_BOXES = _CHECKED + _UNCHECKED

# Box-drawing, block elements, geometric shapes, braille, Hangul filler.
# These are what Steam ASCII art is drawn with.
_ART_RE = re.compile(r"[─-◿⠀-⣿ㅤﾠ]")

_QUOTE_MAP = str.maketrans({
    "‘": "'", "’": "'", "ʼ": "'", "´": "'", "`": "'",
    "“": '"', "”": '"', "…": "...", "–": "-", "—": "-",
})

# ── regexes (Python `re`, not pandas/Arrow, because of back-references) ──
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_STRIKE_TAG_RE = re.compile(r"\[strike\].*?\[/strike\]", re.I | re.S)
_STRIKE_CHAR_RE = re.compile(r"(?:\S̶)+̶?")          # s̶t̶r̶u̶c̶k̶
_BBCODE_RE = re.compile(r"\[/?[a-z0-9*]{1,10}(?:=[^\]]{0,200})?\]", re.I)
_UNCHECKED_ITEM_RE = re.compile(rf"[{_UNCHECKED}][^\n{_BOXES}]*")
_CHECKED_RE = re.compile(rf"[{_CHECKED}]\s*")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{3,}")                      # sooooo -> sooo
_REPEAT_PHRASE_RE = re.compile(r"\b((?:\w+\s+){0,2}\w+)(?:\s+\1\b){2,}", re.I)
_WS_RE = re.compile(r"\s+")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_ANY_WORD_RE = re.compile(r"[^\W\d_]+")
# junk token: letters and digits mixed ("efe1f65fe12"), or 5+ consonants in a
# row ("gdfgdfgd"). "DLCs" and "plzzz" alone never reach the 30% share needed.
_JUNK_TOKEN_RE = re.compile(
    r"^(?=.*\d)(?=.*[a-z])[a-z\d]{5,}$|[bcdfghjklmnpqrstvwxz]{5,}"
)

# Latin-script languages most often mislabelled "english" in the sample
_FOREIGN_LANGS = ["spanish", "portuguese", "german", "french", "dutch",
                  "italian", "turkish", "indonesian", "swedish", "danish",
                  "norwegian", "finnish", "hungarian", "romanian"]
_stopword_sets = None


def _stopwords():
    """English + other-language function words (NLTK), loaded on first use."""
    global _stopword_sets
    if _stopword_sets is None:
        from nltk.corpus import stopwords
        en = set(stopwords.words("english"))
        foreign = {lang: set(stopwords.words(lang)) - en
                   for lang in _FOREIGN_LANGS if lang in stopwords.fileids()}
        _stopword_sets = (en, foreign)
    return _stopword_sets


def foreign_language(text: str):
    """
    Name of the Latin-script language this text is written in, if it is
    clearly not English, else None. Counts each language's common function
    words ("que", "und", "não", "het"): flagged when the best other language
    has at least NOISE_MIN_FOREIGN_WORDS of them and more than
    NOISE_FOREIGN_RATIO times as many as English. Validated on the 50k sample:
    every sampled hit was genuinely non-English; English "Pros + … Cons -"
    lists, which a plain English-word ratio flags, are not.
    """
    en_set, foreign = _stopwords()
    words = [w.lower() for w in _ANY_WORD_RE.findall(text)]
    if not words:
        return None
    en_hits = sum(w in en_set for w in words)
    lang, hits = max(((l, sum(w in s for w in words)) for l, s in foreign.items()),
                     key=lambda x: x[1])
    if hits >= config.NOISE_MIN_FOREIGN_WORDS and hits > config.NOISE_FOREIGN_RATIO * en_hits:
        return lang
    return None


def keyboard_mash_share(text: str) -> float:
    """Share of 4+ character tokens that look like keyboard mashing."""
    tokens = [t for t in re.findall(r"[a-z\d]+", text.lower()) if len(t) >= 4]
    if len(tokens) < 5:
        return 0.0
    return sum(bool(_JUNK_TOKEN_RE.search(t)) for t in tokens) / len(tokens)


def _strip_symbols(text: str) -> str:
    """Drop emoji/symbols/control/combining marks that BERT can't use anyway."""
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in "LNPZ" or ch in "\n\t":
            out.append(ch)
        elif cat in ("Sm", "Sc"):          # + = < > $ € are meaningful
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out)


def normalize_review(text: str) -> str:
    """
    Light, meaning-preserving normalisation shared by both streams.
    Keeps case and punctuation (DistilBERT and VADER both use them).
    """
    if not isinstance(text, str):
        return ""
    # 1. retracted text first, before the strike marks are normalised away
    text = _STRIKE_TAG_RE.sub(" ", text)
    text = _STRIKE_CHAR_RE.sub(" ", text)
    # 2. checkbox templates: drop unticked options, keep ticked ones
    text = _UNCHECKED_ITEM_RE.sub(" ", text)
    text = _CHECKED_RE.sub(" ", text)
    # 3. unicode: 𝐟𝐚𝐧𝐜𝐲 -> fancy, fullwidth -> ascii, curly quotes -> straight
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_MAP)
    # 4. markup and links
    text = _URL_RE.sub(" ", text)
    text = _BBCODE_RE.sub(" ", text)
    # 5. art and symbols
    text = _ART_RE.sub(" ", text)
    text = _strip_symbols(text)
    # 6. spam: "!!!!!!!!" -> "!!!", "oh god oh god oh god" -> "oh god"
    text = _REPEAT_CHAR_RE.sub(r"\1\1\1", text)
    text = _REPEAT_PHRASE_RE.sub(r"\1", text)
    return _WS_RE.sub(" ", text).strip()


def clean_for_transformer(text: str) -> str:
    """Stream B (DistilBERT / BERTopic / VADER) — normalised, nothing else."""
    return normalize_review(text)


def noise_reason(raw: str, cleaned: str) -> str:
    """
    Why a review has no reliable text sentiment, or "" if it is fine.
    Flagged reviews are excluded from model training and headline metrics,
    but kept in the dataframe for the authenticity screen.
    """
    raw = raw if isinstance(raw, str) else ""
    n_raw = max(len(raw), 1)
    words = _ALPHA_WORD_RE.findall(cleaned)

    letters = [c for c in cleaned if c.isalpha()]
    if letters:
        non_latin = sum(1 for c in letters if ord(c) > 0x024F) / len(letters)
        if non_latin > config.NOISE_MAX_NON_LATIN:
            return "non_english"

    if foreign_language(cleaned):
        return "non_english_latin"

    if len(_ART_RE.findall(raw)) / n_raw > config.NOISE_MAX_ART_RATIO:
        return "ascii_art"

    if keyboard_mash_share(cleaned) >= config.NOISE_MIN_MASH_SHARE:
        return "keyboard_mash"

    if len(words) < config.NOISE_MIN_WORDS:
        return "too_little_text"

    raw_words = raw.lower().split()
    if len(raw_words) >= 20 and len(set(raw_words)) / len(raw_words) < 0.2:
        return "repetitive_spam"

    return ""


# ── head + tail truncation for long reviews ─────────────────────────────
def encode_head_tail(tokenizer, texts, max_len: int, head_frac: float):
    """
    Tokenise without padding; reviews longer than max_len keep their opening
    AND their ending instead of only the opening. Steam reviewers very often
    put the verdict last ("TL;DR", "Overall 7/10"), which plain truncation cut
    off — DistilBERT's error rate was ~75% higher on the longest fifth of reviews.
    (Head+tail truncation: Sun et al., 2019, "How to Fine-Tune BERT for Text
    Classification?")
    """
    budget = max_len - 2                       # room for [CLS] and [SEP]
    n_head = int(budget * head_frac)
    n_tail = budget - n_head
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id

    ids = tokenizer(list(texts), add_special_tokens=False, truncation=False,
                    verbose=False)["input_ids"]
    out = []
    for seq in ids:
        if len(seq) > budget:
            seq = seq[:n_head] + (seq[-n_tail:] if n_tail else [])
        out.append([cls_id] + seq + [sep_id])
    return {"input_ids": out, "attention_mask": [[1] * len(s) for s in out]}
