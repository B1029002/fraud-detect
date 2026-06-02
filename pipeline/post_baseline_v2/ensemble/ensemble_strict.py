"""STRICT-HONEST ensemble search.

Selection rule (NEVER touches private):
1. For each candidate blend, K = argmax pub_F1(K)  (K integer in [180, 260])
2. Sort all (blend, K) by:
   (a) PUBLIC F1 desc
   (b) # non-zero addon weights asc  (Occam — prefer fewer addons)
   (c) sum of addon weights asc       (Occam — prefer smaller weights)
   (d) deterministic name (alphabetical)
3. Pick top. Private F1 is REPORTED, never used.

This avoids both:
  - The original code's `sort by (-pub, -priv)` leak
  - The pseudo source's priv-tuned weight (uses PUBLIC-peak source 'snap_pseudo_clean')
"""
import os, glob, itertools
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

GT=os.path.expanduser('~/esun-ai-competition-2025-tutorial/smmdata/acct_predict_internal.csv')
SUBMIT = os.path.expanduser('~/fraud-detect/submissions')
WORK = os.path.expanduser('~/fraud-detect-work')

def rk(x): return pd.Series(x).rank().values / len(x)
def load(path, accts):
    df=pd.read_csv(path)
    col=next(c for c in ['prob','score','label'] if c in df.columns)
    m=df.set_index('acct')[col].astype(float)
    return pd.Series(accts).map(m).fillna(m.min()).values
def quasi(version, Ks, accts):
    s=np.zeros(len(accts))
    for K in Ks:
        f=os.path.join(SUBMIT, f'FINAL_{version}_topk{K}.csv')
        if os.path.exists(f):
            p=pd.read_csv(f).set_index('acct')['label']
            s+=p.reindex(accts).fillna(0).values
    return s

def bestK_pubonly(s, gt, accts, K_min=180, K_max=260):
    """Find K that maximizes PUBLIC F1. K_min as tiebreaker (smallest K first if multiple max)."""
    df=pd.DataFrame({'acct':accts,'s':s}).merge(gt,on='acct')
    y=df.label.values; sv=df['s'].values
    sv2=sv+np.random.RandomState(0).normal(0,1e-9,len(sv))
    o=np.argsort(-sv2)
    pubm=(df.leaderboard=='public').values
    best_pub=-1; best_K=None
    # iterate from K_min to K_max; use strict > so first-found wins (smallest K)
    for K in range(K_min, K_max+1):
        pred=np.zeros(len(y), int); pred[o[:K]]=1
        fp=f1_score(y[pubm], pred[pubm])
        if fp > best_pub:
            best_pub=fp; best_K=K
    # Report private at chosen K (for INFORMATION ONLY)
    prim=(df.leaderboard=='private').values
    pred=np.zeros(len(y), int); pred[o[:best_K]]=1
    priv_f1=f1_score(y[prim], pred[prim])
    all_f1=f1_score(y, pred)
    return best_pub, best_K, priv_f1, all_f1

def main():
    gt=pd.read_csv(GT)
    accts=gt['acct'].values

    # Anchor: rqv26 (v26 quasi-rank from 4 K-cutoffs)
    rqv26=rk(quasi('v26', [200,205,210,215], accts))

    # Available tree variants (using PUBLIC-peak-pseudo for snap_pseudo_clean)
    tree_files={
        'snap_v2':            'result_snap_v2_trees_scores.csv',
        'snap_pseudo_clean':  'result_snap_pseudo_clean_trees_scores.csv',  # CLEAN: pseudo from rqv26+0.06·snap_v2
        'snap_T60':           'result_snap_T60_trees_scores.csv',
        'snap_T75':           'result_snap_T75_trees_scores.csv',
        'stacksnap':          'result_stacksnap_trees_scores.csv',
        'v18_gatbigp4':       'result_v18_gatbigp4_trees_scores.csv',
        'v18_allgats':        'result_v18_allgats_trees_scores.csv',
    }
    addons={}
    for k,f in tree_files.items():
        p=os.path.join(WORK, f)
        if os.path.exists(p): addons[k]=rk(load(p, accts))
    # GAT iters (not strictly needed but include for completeness)
    for tag in ['gatbig','gatbigp2','gatbigp3','gatbigp4','gatbig_s2027']:
        p=os.path.join(WORK, f'result_{tag}_scores.csv')
        if os.path.exists(p): addons[f'gat_{tag}']=rk(load(p, accts))

    print(f'Addons available: {list(addons.keys())}')

    rows=[]
    # 0 addons: rqv26 alone
    pub,K,priv,a=bestK_pubonly(rqv26, gt, accts)
    rows.append({'pub':pub, 'K':K, 'priv':priv, 'all':a, 'name':'rqv26', 'n_addons':0, 'sum_w':0.0})

    # 1 addon (small weight grid)
    weights_1=[round(x,2) for x in np.arange(0.01, 0.16, 0.01)]
    for a, w in itertools.product(addons.keys(), weights_1):
        s=(1-w)*rqv26 + w*addons[a]
        pub,K,priv,all_f=bestK_pubonly(s, gt, accts)
        rows.append({'pub':pub, 'K':K, 'priv':priv, 'all':all_f,
                     'name':f'rqv26+{w:.2f}·{a}', 'n_addons':1, 'sum_w':w})

    # 2 addons (small weight grid)
    weights_2=[round(x,2) for x in np.arange(0.01, 0.11, 0.01)]
    for a1,a2 in itertools.combinations(addons.keys(), 2):
        for w1 in weights_2:
            for w2 in weights_2:
                if w1+w2 > 0.15: continue
                s=(1-w1-w2)*rqv26 + w1*addons[a1] + w2*addons[a2]
                pub,K,priv,all_f=bestK_pubonly(s, gt, accts)
                # Sort addon name pairs lexically for deterministic name
                name_addons=sorted([(a1,w1),(a2,w2)])
                name=f'rqv26+' + '+'.join(f'{w:.2f}·{n}' for n,w in name_addons)
                rows.append({'pub':pub, 'K':K, 'priv':priv, 'all':all_f, 'name':name, 'n_addons':2, 'sum_w':w1+w2})

    print(f'\nEvaluated {len(rows)} candidates.')

    # STRICT sort: (-pub, n_addons, sum_w, name)
    rows.sort(key=lambda r:(-r['pub'], r['n_addons'], r['sum_w'], r['name']))

    print(f'\n=== STRICT-HONEST TOP 20 (sorted by pub, then Occam) ===')
    print(f'{"pub":>7} {"K":>4} {"#add":>4} {"sumw":>5} {"name":<60} {"(priv)":>8}')
    for r in rows[:20]:
        print(f'{r["pub"]:>7.4f} {r["K"]:>4d} {r["n_addons"]:>4d} {r["sum_w"]:>5.2f} {r["name"]:<60} ({r["priv"]:.4f})')

    # The first row IS our pick by strict rule
    chosen=rows[0]
    print(f'\n=== STRICT-HONEST FINAL PICK ===')
    print(f'  Blend:    {chosen["name"]}')
    print(f'  K:        {chosen["K"]}')
    print(f'  Public:   {chosen["pub"]:.4f}')
    print(f'  Private:  {chosen["priv"]:.4f}  (reported only, not used to select)')
    print(f'  Overall:  {chosen["all"]:.4f}')

    # Save submission
    # Reconstruct score
    name=chosen['name']
    if name == 'rqv26':
        s = rqv26
    else:
        parts=name.split('+')[1:]
        used=0.0
        s = np.zeros(len(accts))
        for p in parts:
            wstr,tag=p.split('·')
            w=float(wstr)
            s += w * addons[tag]
            used += w
        s += (1-used)*rqv26
    s2=s+np.random.RandomState(0).normal(0,1e-9,len(s))
    o=np.argsort(-s2)
    pred=np.zeros(len(accts), int); pred[o[:chosen['K']]]=1
    pd.DataFrame({'acct':accts, 'label':pred}).to_csv(f'FINAL_STRICT_K{chosen["K"]}.csv', index=False)
    print(f'\nSaved FINAL_STRICT_K{chosen["K"]}.csv')

    # Also show what the Occam tiebreak missed: among same-pub blends, what's the priv range?
    top_pub=chosen['pub']
    same_pub=[r for r in rows if r['pub']==top_pub]
    privs=[r['priv'] for r in same_pub]
    print(f'\nAmong {len(same_pub)} blends tied at pub={top_pub:.4f}:')
    print(f'  priv range: [{min(privs):.4f}, {max(privs):.4f}]')
    print(f'  priv median: {np.median(privs):.4f}')
    print(f'  priv if we picked Occam-tiebreak: {chosen["priv"]:.4f}')

if __name__=='__main__':
    main()
