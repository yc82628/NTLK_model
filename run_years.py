"""
run_years.py — Run the full pipeline once per year, one after another, and
collect the results into one comparison table.

    python run_years.py                    # every year in data/yearly
    python run_years.py 2018 2019 2020     # just these years
    python run_years.py --collect          # only rebuild the summary from logs
    python run_years.py --profile low      # memory profile/device flags are
    python run_years.py 2019 --device cpu  #   passed on to main.py

Each year runs in its own process (so memory is fully released between years)
and writes to results/year_<YEAR>/, with its log in results/year_<YEAR>/run.log.
The summary is rewritten after every year, so a stopped batch keeps what
finished:  results/yearly_summary.csv
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

import pandas as pd

import config


def _available_years():
    with open(os.path.join(config.YEARLY_DIR, "manifest.json")) as f:
        return sorted(int(y) for y in json.load(f)["by_year"])


def _summarise(year: int, log_text: str, returncode: int, minutes: float) -> dict:
    out = os.path.join(config.BASE_OUT_DIR, f"year_{year}")
    row = {"year": year, "status": "ok" if returncode == 0 else "failed",
           "minutes": round(minutes, 1)}

    m = re.search(r"Only ([\d,]+) usable reviews", log_text)
    if m:
        row["status"] = f"skipped: only {m.group(1)} usable reviews"
        return row

    m = re.search(r"\[SAMPLE\] ([\d,]+) reviews \| (\d+) genres", log_text)
    if m:
        row["sample"] = int(m.group(1).replace(",", ""))
        row["genres"] = int(m.group(2))
    m = re.search(r"\[NOISE\] ([\d,]+) reviews \(([\d.]+)%\)", log_text)
    if m:
        row["noise_flagged"] = int(m.group(1).replace(",", ""))
        row["noise_pct"] = float(m.group(2))
    m = re.search(r"OVERALL PEAK\s+([\d.]+) GB", log_text)
    if m:
        row["peak_ram_gb"] = float(m.group(1))

    metrics = os.path.join(out, "tables", "sentiment_metrics.csv")
    if row["status"] == "ok" and os.path.exists(metrics):
        mt = pd.read_csv(metrics)
        sub = mt[mt["subset"] == "all"] if "subset" in mt else mt
        for model in ("DistilBERT", "VADER"):
            r = sub[sub["model"] == model]
            if len(r):
                row[f"{model.lower()}_f1"] = round(float(r["f1_macro"].iloc[0]), 4)
                row[f"{model.lower()}_acc"] = round(float(r["accuracy"].iloc[0]), 4)
        row["test_reviews"] = int(sub["n"].iloc[0]) if "n" in sub else None
    ranking = os.path.join(out, "tables", "ranking_metrics.csv")
    if row["status"] == "ok" and os.path.exists(ranking):
        rk = pd.read_csv(ranking)
        r = rk[rk["model"].str.startswith("DistilBERT")]
        if len(r):
            row["distilbert_auc"] = round(float(r["roc_auc"].iloc[0]), 4)
    return row


def _collect():
    """Rebuild the summary from existing results/year_*/run.log files."""
    rows = []
    for year in _available_years():
        log_path = os.path.join(config.BASE_OUT_DIR, f"year_{year}", "run.log")
        if not os.path.exists(log_path):
            continue
        with open(log_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        done = re.search(r"Pipeline complete in ([\d.]+) minutes", text)
        rows.append(_summarise(year, text, 0 if done else 1,
                               float(done.group(1)) if done else 0.0))
    path = os.path.join(config.BASE_OUT_DIR, "yearly_summary.csv")
    pd.DataFrame(rows).sort_values("year").to_csv(path, index=False)
    print(pd.DataFrame(rows).sort_values("year").to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Run main.py once per year")
    parser.add_argument("years", nargs="*", type=int)
    parser.add_argument("--collect", action="store_true",
                        help="only rebuild the summary from existing logs")
    parser.add_argument("--profile", choices=["auto", "full", "standard", "low"])
    parser.add_argument("--max-ram", type=float, metavar="GB")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])
    args = parser.parse_args()
    if args.collect:
        _collect()
        return
    years = args.years or _available_years()
    passthrough = []
    for flag, value in (("--profile", args.profile), ("--max-ram", args.max_ram),
                        ("--device", args.device)):
        if value is not None:
            passthrough += [flag, str(value)]
    summary_path = os.path.join(config.BASE_OUT_DIR, "yearly_summary.csv")
    rows = []
    if os.path.exists(summary_path):        # keep years finished in earlier batches
        old = pd.read_csv(summary_path)
        rows = [r for r in old.to_dict("records") if int(r["year"]) not in years]

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    for year in years:
        out = os.path.join(config.BASE_OUT_DIR, f"year_{year}")
        os.makedirs(out, exist_ok=True)
        log_path = os.path.join(out, "run.log")
        print(f"[YEARS] {year}: running (log: {log_path})", flush=True)
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as log:
            rc = subprocess.call([sys.executable, "main.py", "--year", str(year)]
                                 + passthrough,
                                 stdout=log, stderr=subprocess.STDOUT, env=env)
        minutes = (time.time() - t0) / 60
        with open(log_path, encoding="utf-8", errors="replace") as f:
            row = _summarise(year, f.read(), rc, minutes)
        rows.append(row)
        print(f"[YEARS] {year}: {row['status']} in {minutes:.1f} min"
              + (f", DistilBERT F1 {row['distilbert_f1']}" if "distilbert_f1" in row else ""),
              flush=True)
        pd.DataFrame(rows).sort_values("year").to_csv(summary_path, index=False)

    print(f"\n[YEARS] Summary: {summary_path}")
    print(pd.DataFrame(rows).sort_values("year").to_string(index=False))


if __name__ == "__main__":
    main()
