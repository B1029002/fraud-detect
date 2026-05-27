"""V10 features: v9 + FraudGT OOF/test score as a stacking feature.

Adds `fraudgt_score` column to v9 train and test parquets:
  - For training accts: use FraudGT OOF prediction
  - For test accts: use FraudGT averaged test prediction
  - For accts not covered (low activity, missed by FraudGT train mask): fill with 0
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROOT_REPO = Path('/home/railohail/esun-ai-competition-2025-tutorial')

# Inputs - 3-seed averaged FraudGT
TRAIN_OOF = ROOT_REPO / 'result_oof_avg3.csv'        # acct, fraudgt_oof (3-seed rank avg)
TEST_SCORES = ROOT_REPO / 'result_scores_avg3.csv'   # acct, fraudgt_score (3-seed rank avg)


def main():
    print("Loading FraudGT outputs...")
    oof = pd.read_csv(TRAIN_OOF).rename(columns={'fraudgt_oof': 'fraudgt_score'})
    test_scores = pd.read_csv(TEST_SCORES)
    # column is already 'fraudgt_score' from the 3-seed avg file
    if 'score' in test_scores.columns:
        test_scores = test_scores.rename(columns={'score': 'fraudgt_score'})
    print(f"  OOF: {len(oof)} train accts, mean={oof['fraudgt_score'].mean():.4f}")
    print(f"  test: {len(test_scores)} accts, mean={test_scores['fraudgt_score'].mean():.4f}")

    # Build a single acct -> score map
    # For accts in both (shouldn't happen since train and test mask are disjoint), use OOF
    score_map = pd.concat([oof, test_scores], ignore_index=True).drop_duplicates('acct', keep='first')
    print(f"  combined: {len(score_map)} accts")

    print("\nMerging into v9 train...")
    tr9 = pd.read_parquet(ROOT / 'feats_train_v9.parquet')
    print(f"  v9 train: {tr9.shape}, unique accts: {tr9['acct'].nunique()}")
    tr10 = tr9.merge(score_map, on='acct', how='left')
    n_missing = tr10['fraudgt_score'].isna().sum()
    print(f"  missing fraudgt_score: {n_missing} rows ({n_missing/len(tr10)*100:.1f}%)")
    tr10['fraudgt_score'] = tr10['fraudgt_score'].fillna(0)
    tr10.to_parquet(ROOT / 'feats_train_v10.parquet', index=False)
    print(f"  saved v10 train: {tr10.shape}")

    print("\nMerging into v9 test...")
    te9 = pd.read_parquet(ROOT / 'feats_test_v9.parquet')
    print(f"  v9 test: {te9.shape}")
    te10 = te9.merge(score_map, on='acct', how='left')
    n_missing = te10['fraudgt_score'].isna().sum()
    print(f"  missing: {n_missing} ({n_missing/len(te10)*100:.1f}%)")
    te10['fraudgt_score'] = te10['fraudgt_score'].fillna(0)
    te10.to_parquet(ROOT / 'feats_test_v10.parquet', index=False)
    print(f"  saved v10 test: {te10.shape}")

    # Also propagate to extras if present
    extras_path = ROOT / 'feats_train_extra_45_105_v9.parquet'
    if extras_path.exists():
        print("\nMerging extras...")
        ex9 = pd.read_parquet(extras_path)
        ex10 = ex9.merge(score_map, on='acct', how='left')
        ex10['fraudgt_score'] = ex10['fraudgt_score'].fillna(0)
        ex10.to_parquet(ROOT / 'feats_train_extra_45_105_v10.parquet', index=False)
        print(f"  saved extras: {ex10.shape}")

    print("\nDone.")


if __name__ == '__main__':
    main()
