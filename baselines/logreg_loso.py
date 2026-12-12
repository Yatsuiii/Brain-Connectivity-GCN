"""Cheap baseline: logistic regression on Fisher z functional connectivity, leave one site out.

Downloads the ABIDE I CPAC filt_global CC200 time series from the public fcp-indi bucket,
builds the upper triangle of the 200x200 correlation matrix per subject, and scores
L2 logistic regression with each site held out in turn. Run 21 Nov 2026; output in
logreg_loso_2026-11-21.txt. Subjects whose time series failed to download or had
fewer than 10 rows are dropped, so n is lower than in the GCN tables.

    python baselines/logreg_loso.py
"""
import os, sys, urllib.request, concurrent.futures as cf, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
B="https://fcp-indi.s3.amazonaws.com/data/Projects/ABIDE_Initiative/"
D="abide"; os.makedirs(D,exist_ok=True)
pf=f"{D}/pheno.csv"
if not os.path.exists(pf): urllib.request.urlretrieve(B+"Phenotypic_V1_0b_preprocessed1.csv",pf)
ph=pd.read_csv(pf); ph=ph[ph.FILE_ID!="no_filename"]
def grp(s):
    for k in ["UCLA","UM","LEUVEN"]:
        if s.startswith(k): return k
    return s
ph["G"]=ph.SITE_ID.map(grp)
def get(fid):
    p=f"{D}/{fid}.1D"
    if not os.path.exists(p):
        try: urllib.request.urlretrieve(B+f"Outputs/cpac/filt_global/rois_cc200/{fid}_rois_cc200.1D",p)
        except Exception as e: return None
    return p
with cf.ThreadPoolExecutor(16) as ex: paths=list(ex.map(get,ph.FILE_ID))
ph["path"]=paths; ph=ph[ph.path.notna()]
iu=np.triu_indices(200,1)
def fc(p):
    x=np.loadtxt(p); 
    if x.ndim<2 or x.shape[0]<10: return None
    c=np.corrcoef(x.T); c=np.nan_to_num(c); c=np.clip(c,-0.999,0.999); return np.arctanh(c[iu])
X=[fc(p) for p in ph.path]; keep=[x is not None for x in X]
ph=ph[keep]; X=np.array([x for x in X if x is not None]); y=(ph.DX_GROUP.values==1).astype(int); g=ph.G.values
def loso(sites,C=0.01):
    m=np.isin(g,sites); Xs,ys,gs=X[m],y[m],g[m]; aucs={}; pooled=np.zeros(len(ys))
    for s in sites:
        te=gs==s; clf=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=2000))
        clf.fit(Xs[~te],ys[~te]); p=clf.predict_proba(Xs[te])[:,1]; pooled[te]=p; aucs[s]=roc_auc_score(ys[te],p)
    return m.sum(), aucs, np.mean(list(aucs.values())), roc_auc_score(ys,pooled)
four=["NYU","USM","UCLA","UM"]
for C in [0.001,0.01,0.1]:
    n,a,mean,pool=loso(four,C); print("4site C",C,"n",n,"mean",round(mean,4),"pooled",round(pool,4),{k:round(v,3) for k,v in a.items()})
allg=sorted(set(g))
n,a,mean,pool=loso(allg,0.01); print("allsite n",n,"groups",len(allg),"mean",round(mean,4),"pooled",round(pool,4))
