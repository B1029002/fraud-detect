"""Stack T=60+75+91+105 training snapshots + pseudo-positives from best blend."""
import os, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, average_precision_score
DATA_DIR = os.path.expanduser('~/esun-ai-competition-2025-tutorial/smmdata')
T_TRAINS=[60,75,91,105]; T_TEST=121; LABEL_WINDOW=30
N_SPLITS=5; SEEDS=[42,1337,2024]
XGB_DEV=os.environ.get('XGB_DEVICE','cuda:1')
PSEUDO_TOP=100; PARENT_W=0.06

def add_gat(feat,oof,sco,col):
    o=pd.read_csv(oof).rename(columns={'fraudgt_oof':'score'})
    t=pd.read_csv(sco)
    sm=pd.concat([o[['acct','score']],t[['acct','score']]],ignore_index=True).drop_duplicates('acct',keep='first')
    m=dict(zip(sm['acct'].values,sm['score'].values.astype(np.float32)))
    feat[col]=feat['acct'].map(m).fillna(0.0).astype(np.float32); return feat
def add_all_gats(f):
    tags=[]
    for t in ['gatbig','gatbigp2','gatbigp3','gatbigp4','gatbig_s2027']:
        if os.path.exists(f'result_{t}_oof.csv'):
            f=add_gat(f,f'result_{t}_oof.csv',f'result_{t}_scores.csv',f'gat_{t}'); tags.append(t)
    f['gat_avg']=np.mean([f[f'gat_{t}'].values for t in tags],axis=0)
    return f
def rk(x): return pd.Series(x).rank().values/len(x)

df_alert=pd.read_csv(os.path.join(DATA_DIR,'acct_alert.csv'))
df_test_in=pd.read_csv(os.path.join(DATA_DIR,'acct_predict.csv'))
test_set=set(df_test_in['acct'])

# Build pseudo from current best blend
te_accts=df_test_in.acct.values
qv26=pd.Series(0,index=te_accts,dtype=float)
for K in [200,205,210,215]:
    p=pd.read_csv(os.path.expanduser(f'~/fraud-detect/submissions/FINAL_v26_topk{K}.csv')).set_index('acct')['label']
    qv26 += p.reindex(qv26.index).fillna(0).values
sv2=pd.read_csv('result_snap_v2_multiseed_scores.csv').set_index('acct').reindex(te_accts).fillna(0)['score'].values
score=(1-PARENT_W)*rk(qv26.values)+PARENT_W*rk(sv2)
pseudo_accts=set(te_accts[np.argsort(-score)[:PSEUDO_TOP]])

# Stack training data
blocks=[]; ys=[]
for T in T_TRAINS:
    f=add_all_gats(pd.read_parquet(f'/tmp/features_T{T}.parquet'))
    alert_known=set(df_alert[df_alert['event_date']<=T]['acct'])
    true_pos=set(df_alert[(df_alert['event_date']>T)&(df_alert['event_date']<=T+LABEL_WINDOW)]['acct'])
    combined_pos=true_pos | pseudo_accts
    is_esun=f['is_esun'].astype(bool).values
    active=(f['send_cnt'].values+f['recv_cnt'].values)>=5
    in_test=f['acct'].isin(test_set).values
    in_pseudo=f['acct'].isin(pseudo_accts).values
    in_known=f['acct'].isin(alert_known).values
    train_mask=((~in_test) | in_pseudo) & is_esun & active & (~in_known)
    sel=f[train_mask].reset_index(drop=True)
    y=sel['acct'].isin(combined_pos).astype(int).values
    sel['T_cut']=T
    print(f'T={T}: {len(sel)} ({y.sum()} pos)', flush=True)
    blocks.append(sel); ys.append(y)

feat_tr=pd.concat(blocks,ignore_index=True)
y=np.concatenate(ys)
print(f'Stacked: {len(feat_tr)} ({y.sum()} pos)', flush=True)

feat_te=add_all_gats(pd.read_parquet(f'/tmp/features_T{T_TEST}.parquet'))
te=df_test_in[['acct']].merge(feat_te,on='acct',how='left').fillna(0).reset_index(drop=True)
drop=['acct','is_esun','alert_known_at_snapshot','event_date']
cols=[c for c in feat_tr.columns if c in te.columns and c not in drop]
X=feat_tr[cols].astype('float32').replace([np.inf,-np.inf],0).fillna(0).values
Xt=te[cols].astype('float32').replace([np.inf,-np.inf],0).fillna(0).values
pw=(len(y)-y.sum())/max(y.sum(),1)

test_oof=[]
for sd in SEEDS:
    print(f'## seed={sd}', flush=True)
    skf=StratifiedKFold(N_SPLITS,shuffle=True,random_state=sd)
    tx=np.zeros(len(Xt),np.float32)
    for fold,(tri,va) in enumerate(skf.split(X,y)):
        ytr=y[tri]; yva=y[va]
        m=xgb.XGBClassifier(n_estimators=2000,learning_rate=0.03,max_depth=6,subsample=0.8,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=1.0,scale_pos_weight=pw,eval_metric='aucpr',random_state=sd,early_stopping_rounds=100,tree_method='hist',device=XGB_DEV)
        m.fit(X[tri],ytr,eval_set=[(X[va],yva)],verbose=False); tx+=m.predict_proba(Xt)[:,1]/N_SPLITS
        print(f'  fold {fold+1}: XGB={average_precision_score(yva,m.predict_proba(X[va])[:,1]):.4f}', flush=True)
    test_oof.append(tx)

ens=np.mean([rk(t) for t in test_oof],axis=0)
pd.DataFrame({'acct':te['acct'].values,'score':rk(ens)}).to_csv('result_stacksnap_pseudo_trees_scores.csv',index=False)
print('Saved result_stacksnap_pseudo_trees_scores.csv', flush=True)
