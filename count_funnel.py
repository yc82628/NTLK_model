import pandas as pd
from config import REVIEWS_PATH, GAMES_PATH, READ_CHUNK, MIN_REVIEW_LEN

games = pd.read_csv(GAMES_PATH)
valid_titles = set(games['name'].dropna())   # check the actual column name

total = english = long_enough = matched = 0

for chunk in pd.read_csv(REVIEWS_PATH, chunksize=READ_CHUNK):
    total += len(chunk)

    c = chunk[chunk['language'] == 'english']   # check the actual column name
    english += len(c)

    c = c[c['review'].astype(str).str.split().str.len() >= MIN_REVIEW_LEN]
    long_enough += len(c)

    c = c[c['app_name'].isin(valid_titles)]
    matched += len(c)

print(f"Raw:            {total:,}")
print(f"English:        {english:,}")
print(f"≥15 tokens:     {long_enough:,}")
print(f"Genre matched:  {matched:,}")