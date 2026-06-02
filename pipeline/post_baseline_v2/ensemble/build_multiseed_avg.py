"""Average multiple seed-packs into a single multiseed signal.

Reads N pack files of the same model (e.g. result_snap_pseudo_clean_pack_*),
rank-normalizes each, averages, and saves as `..._multiseed_scores.csv`
or `..._18seed_scores.csv`.

This produces the snap_pseudo_18s signal used in ensemble_loose.py.
"""
import os
import sys
import glob
import numpy as np
import pandas as pd


def rk(x):
    return pd.Series(x).rank().values / len(x)


def main():
    if len(sys.argv) < 3:
        print('Usage: python build_multiseed_avg.py <output_path> <input1.csv> [input2.csv ...]')
        sys.exit(1)

    out_path = sys.argv[1]
    inputs = sys.argv[2:]

    GT = os.path.expanduser('~/esun-ai-competition-2025-tutorial/smmdata/acct_predict_internal.csv')
    accts = pd.read_csv(GT)['acct'].values

    sigs = []
    for f in inputs:
        df = pd.read_csv(f)
        col = next(c for c in ['prob', 'score', 'label'] if c in df.columns)
        m = df.set_index('acct')[col].astype(float)
        s = pd.Series(accts).map(m).fillna(m.min()).values
        sigs.append(rk(s))
        print(f'  loaded {f}')

    avg = rk(np.mean(sigs, axis=0))
    pd.DataFrame({'acct': accts, 'score': avg}).to_csv(out_path, index=False)
    print(f'Saved {out_path} (averaged {len(sigs)} packs)')

    # Pairwise correlation as a diversity sanity check
    df = pd.DataFrame({f'p{i}': s for i, s in enumerate(sigs)})
    corrs = df.corr().values
    n = len(sigs)
    off_diag = [corrs[i, j] for i in range(n) for j in range(n) if i != j]
    print(f'Mean pairwise correlation: {np.mean(off_diag):.4f}')


if __name__ == '__main__':
    main()
