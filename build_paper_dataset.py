"""
Build a stratified BoT-IoT subset of n=2056 rows (per Scientific Reports paper scale)
for closer replication of reported ~99.22% multiclass results.

Requires data/archive/reduced_data_4.csv (from your BoT-IoT preprocessing).
Output: data/archive/bot_iot_paper_2056.csv

Usage:
  python build_paper_dataset.py
  set MOBCF_DATA=...\\bot_iot_paper_2056.csv
  python generate_results.py
"""
import os
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "archive")
SOURCE = os.path.join(DATA_DIR, "reduced_data_4.csv")
OUT = os.path.join(DATA_DIR, "bot_iot_paper_2056.csv")
N_TOTAL = 2056


def main():
    if not os.path.exists(SOURCE):
        print(f"Missing source: {SOURCE}")
        return
    df = pd.read_csv(SOURCE, low_memory=False)
    if "category" not in df.columns:
        print("Expected column 'category' not found.")
        return
    if len(df) < N_TOTAL:
        print(f"Source has only {len(df)} rows; need at least {N_TOTAL}.")
        return
    y = df["category"]
    sss = StratifiedShuffleSplit(n_splits=1, train_size=N_TOTAL, random_state=42)
    idx, _ = next(sss.split(df, y))
    df_small = df.iloc[idx].reset_index(drop=True)
    df_small.to_csv(OUT, index=False)
    print(f"Wrote {len(df_small)} rows to {OUT}")
    print(df_small["category"].value_counts())


if __name__ == "__main__":
    main()
