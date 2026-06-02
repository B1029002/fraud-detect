"""Train snap (T_train=105, T_test=121) — labels = alerts in (105, 135]
Note: there is potential overlap with test target (121, 151]. By design,
we exclude any acct in the test pool from training (in_test mask).
"""
import os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, average_precision_score

DATA_DIR = os.path.expanduser('~/esun-ai-competition-2025-tutorial/smmdata')
T_TRAIN=105; T_TEST=121; LABEL_WINDOW=30; N_SPLITS=5
SEEDS=[42, 1337, 2024]
XGB_DEV=os.environ.get('XGB_DEVICE','cuda:0'); CAT_DEV=os.environ.get('CAT_DEVICE','0')
USE_PSEUDO=(len(sys.argv)>1 and sys.argv[1]=='pseudo')
TAG = 'snap_T105_pseudo' if USE_PSEUDO else 'snap_T105'
PSEUDO_TOP=100; PARENT_W=0.06

def add_gat(feat,oof,sco,col):
    o=pd.read_csv(oof).rename(columns={'fraudgt_oof':'score'})
    t=pd.read_csv(sco)
    sm=pd.concat([o[['acct','score']],t[['acct','score']]],ignore_index=True).drop_duplicates('acct',keep='first')
    m=dict(zip(sm['acct'].values,sm['score'].values.astype(np.float32)))
    feat[col]=feat['acct'].map(m).fillna(0.0).astype(np.float32); return feat

def add_all_gats(f):
    # Now use ALL available big-GAT seeds for stronger gat_avg
    tags=[]
    for t in ['gatbig','gatbigp2','gatbigp3','gatbigp4','gatbig_s2027',
             'gatbigp3_s1234','gatbigp3_s5678','gatbigp3_s9999','gatbigp3_s1357']:
        if os.path.exists(f'result_{t}_oof.csv') and os.path.exists(f'result_{t}_scores.csv'):
            f=add_gat(f,f'result_{t}_oof.csv',f'result_{t}_scores.csv',f'gat_{t}')
            tags.append(t)
    if tags:
        f['gat_avg']=np.mean([f[f'gat_{t}'].values for t in tags],axis=0)
    return f, tags

def rk(x): return pd.Series(x).rank().values/len(x)

df_alert=pd.read_csv(os.path.join(DATA_DIR,'acct_alert.csv'))
df_test_in=pd.read_csv(os.path.join(DATA_DIR,'acct_predict.csv'))
test_set=set(df_test_in['acct'])
feat_tr,used_gat=add_all_gats(pd.read_parquet(f'/tmp/features_T{T_TRAIN}.parquet'))
feat_te,_=add_all_gats(pd.read_parquet(f'/tmp/features_T{T_TEST}.parquet'))
print(f'Using gats: {used_gat}')

alert_known=set(df_alert[df_alert['event_date']<=T_TRAIN]['acct'])
true_pos=set(df_alert[(df_alert['event_date']>T_TRAIN)&(df_alert['event_date']<=T_TRAIN+LABEL_WINDOW)]['acct'])

if USE_PSEUDO:
    te_accts=df_test_in.acct.values
    qv26=pd.Series(0,index=te_accts,dtype=float)
    for K in [200,205,210,215]:
        p=pd.read_csv(os.path.expanduser(f'~/fraud-detect/submissions/FINAL_v26_topk{K}.csv')).set_index('acct')['label']
        qv26 += p.reindex(qv26.index).fillna(0).values
    sv2=pd.read_csv('result_snap_v2_multiseed_scores.csv').set_index('acct').reindex(te_accts).fillna(0)['score'].values
    score=(1-PARENT_W)*rk(qv26.values)+PARENT_W*rk(sv2)
    pseudo_accts=set(te_accts[np.argsort(-score)[:PSEUDO_TOP]])
    combined_pos=true_pos | pseudo_accts
else:
    pseudo_accts=set()
    combined_pos=true_pos

is_esun=feat_tr['is_esun'].astype(bool).values
active=(feat_tr['send_cnt'].values+feat_tr['recv_cnt'].values)>=5
in_test=feat_tr['acct'].isin(test_set).values
in_pseudo=feat_tr['acct'].isin(pseudo_accts).values
in_known=feat_tr['acct'].isin(alert_known).values
train_mask=(((~in_test) | in_pseudo) if USE_PSEUDO else (~in_test)) & is_esun & active & (~in_known)
tr=feat_tr[train_mask].reset_index(drop=True)
y=tr['acct'].isin(combined_pos).astype(int).values
print(f'[{TAG}] train: {len(tr)} ({y.sum()} positives, {len(pseudo_accts)} pseudo, alerts_known={len(alert_known)})')

te=df_test_in[['acct']].merge(feat_te,on='acct',how='left').fillna(0).reset_index(drop=True)
drop=['acct','is_esun','alert_known_at_snapshot','event_date']
cols=[c for c in tr.columns if c in te.columns and c not in drop]
X=tr[cols].astype('float32').replace([np.inf,-np.inf],0).fillna(0).values
Xt=te[cols].astype('float32').replace([np.inf,-np.inf],0).fillna(0).values
pw=(len(y)-y.sum())/max(y.sum(),1)

test_oof={'x':[],'c':[]}
for sd in SEEDS:
    print(f'## seed={sd}')
    skf=StratifiedKFold(N_SPLITS,shuffle=True,random_state=sd)
    tx=np.zeros(len(Xt),np.float32); tc=tx.copy()
    for fold,(tri,va) in enumerate(skf.split(X,y)):
        ytr=y[tri]; yva=y[va]
        m=xgb.XGBClassifier(n_estimators=2000,learning_rate=0.03,max_depth=6,subsample=0.8,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=1.0,scale_pos_weight=pw,eval_metric='aucpr',random_state=sd,early_stopping_rounds=100,tree_method='hist',device=XGB_DEV)
        m.fit(X[tri],ytr,eval_set=[(X[va],yva)],verbose=False); tx+=m.predict_proba(Xt)[:,1]/N_SPLITS
        try:
            cm=CatBoostClassifier(iterations=2000,learning_rate=0.03,depth=6,l2_leaf_reg=3.0,scale_pos_weight=pw,eval_metric='PRAUC',random_seed=sd+2,early_stopping_rounds=100,verbose=False,task_type='GPU',devices=CAT_DEV,allow_writing_files=False)
            cm.fit(X[tri],ytr,eval_set=(X[va],yva),use_best_model=True); tc+=cm.predict_proba(Xt)[:,1]/N_SPLITS
        except Exception as e:
            print(f'  CAT failed: {e}; using XGB only for this fold')
            tc += m.predict_proba(Xt)[:,1]/N_SPLITS  # fall back: duplicate XGB pred
        print(f'  fold {fold+1}: XGB={average_precision_score(yva,m.predict_proba(X[va])[:,1]):.4f}')
    test_oof['x'].append(tx); test_oof['c'].append(tc)

tx_r=np.mean([rk(t) for t in test_oof['x']],axis=0)
tc_r=np.mean([rk(t) for t in test_oof['c']],axis=0)
ens=(tx_r+tc_r)/2
pd.DataFrame({'acct':te['acct'].values,'score':rk(ens)}).to_csv(f'result_{TAG}_trees_scores.csv',index=False)
print(f'Saved result_{TAG}_trees_scores.csv')
