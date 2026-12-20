"""Controlled graph-family node classification. Pure NumPy/SciPy implementation.
Run: python experiment.py (outputs into results/ relative to this file).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import json, csv, time, platform
import numpy as np
import scipy
from scipy import sparse
from sklearn.metrics import f1_score
import sklearn

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
N, K, D, DEG = 240, 3, 16, 10
SEEDS = [11, 23, 37, 51, 83]
TRAIN_H = [.2,.4,.6,.8,.9]
TEST_H = [.2,.4,.5,.6,.7,.8,.9]
MODELS = ["MLP", "GCN", "GraphSAGE"]
EPOCHS, LR = 120, .015
TRAIN, VAL, TEST = 8, 3, 5
# Common semantic universe: orthonormal class prototypes, fixed across graphs.
CENTERS = np.linalg.qr(np.random.default_rng(2026).normal(size=(D,K)))[0].T * 1.2

def graph(h, seed):
    # independent node and edge RNGs; same graph ID shares features across h
    r = np.random.default_rng(seed)
    y = np.repeat(np.arange(K), N//K)
    r.shuffle(y)
    x = CENTERS[y] + r.normal(size=(N,D))
    u,v = np.triu_indices(N,1)
    same = y[u] == y[v]
    m = N*DEG//2
    edge_rng = np.random.default_rng(seed+59217)
    a = edge_rng.choice(np.flatnonzero(same), round(h*m), replace=False)
    b = edge_rng.choice(np.flatnonzero(~same), m-len(a), replace=False)
    ix = np.concatenate([a,b])
    i,j = u[ix],v[ix]
    A = sparse.csr_matrix((np.ones(2*m),(np.r_[i,j],np.r_[j,i])),shape=(N,N))
    degrees = np.asarray(A.sum(1)).ravel()
    Id = sparse.eye(N,format="csr")
    St = A + Id
    invsqrt = sparse.diags(1/np.sqrt(degrees+1))
    S = (invsqrt @ St @ invsqrt).tocsr()
    M = (sparse.diags(1/np.maximum(degrees,1)) @ A).tocsr()
    assert A.nnz==2*m and abs(np.mean(y[i]==y[j])-h)<1e-9
    return dict(x=x,y=y,A=A,S=S,M=M,h=h,seed=seed)

def bundle(graphs):
    return dict(x=np.concatenate([g["x"] for g in graphs]),y=np.concatenate([g["y"] for g in graphs]),
                S=sparse.block_diag([g["S"] for g in graphs],format="csr"),
                M=sparse.block_diag([g["M"] for g in graphs],format="csr"))

def transform(z, g, model):
    if model == "MLP": return z
    if model == "GCN": return g["S"] @ z
    return np.concatenate([z, g["M"] @ z],axis=1)

def back_transform(dz,g,model):
    if model == "MLP": return dz
    if model == "GCN": return g["S"].T @ dz
    a,b=np.split(dz,2,axis=1)
    return a + g["M"].T @ b

def initialize(model,seed):
    r=np.random.default_rng(seed)
    k=2 if model=="GraphSAGE" else 1
    hidden=12 if k==2 else 24
    return [r.normal(0,np.sqrt(2/(D*k)),(D*k,hidden)),np.zeros(hidden),
            r.normal(0,np.sqrt(2/(hidden*k)),(hidden*k,K)),np.zeros(K)]

def forward(p,g,model):
    W1,b1,W2,b2=p
    v1=transform(g["x"],g,model)
    z1=v1@W1+b1
    a1=np.maximum(z1,0)
    v2=transform(a1,g,model)
    logits=v2@W2+b2
    return logits,(v1,z1,v2)

def loss_grad(p,g,model,grad=True):
    logits,(v1,z1,v2)=forward(p,g,model)
    q=logits-logits.max(1,keepdims=True)
    logden=np.log(np.exp(q).sum(1))
    y=g["y"]; rows=np.arange(len(y))
    loss=np.mean(logden-q[rows,y])
    if not grad: return float(loss)
    probs=np.exp(q-logden[:,None])
    probs[rows,y]-=1
    probs/=len(y)
    dW2=v2.T@probs
    da1=back_transform(probs@p[2].T,g,model)
    dz1=da1*(z1>0)
    return float(loss),[v1.T@dz1,dz1.sum(0),dW2,probs.sum(0)]

def gradient_check():
    g=bundle([graph(.6,111)])
    errors={}
    for model in MODELS:
        p=initialize(model,17)
        _,grads=loss_grad(p,g,model)
        errs=[]
        # central finite difference for selected entries in every parameter array
        for a,d in zip(p,grads):
            for ind in list(np.ndindex(a.shape))[:4]:
                o=a[ind];eps=1e-5
                a[ind]=o+eps;lo=loss_grad(p,g,model,False)
                a[ind]=o-eps;hi=loss_grad(p,g,model,False)
                a[ind]=o;num=(lo-hi)/(2*eps)
                errs.append(abs(num-d[ind]))
        errors[model]=max(errs)
        assert errors[model] < 2e-5, errors
    return errors

def score(p,g,model):
    pred=forward(p,g,model)[0].argmax(1)
    return float(np.mean(pred==g["y"])),float(f1_score(g["y"],pred,average="macro"))

def fit(train,val,model,seed):
    p=initialize(model,seed)
    m=[np.zeros_like(a) for a in p];v=[np.zeros_like(a) for a in p]
    best=None; best_loss=float("inf"); best_ep=0;hist=[]
    for ep in range(1,EPOCHS+1):
        train_loss,g=loss_grad(p,train,model)
        for i in range(len(p)):
            m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]**2
            p[i]-=LR*(m[i]/(1-.9**ep))/(np.sqrt(v[i]/(1-.999**ep))+1e-8)
        vl=loss_grad(p,val,model,False)
        hist.append((ep,train_loss,vl))
        if vl<best_loss:
            best_loss=vl; best=[a.copy() for a in p];best_ep=ep
    return best,best_ep,hist

def save_csv(filename,rows):
    with (OUT/filename).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    start=time.perf_counter()
    check=gradient_check()
    print("Gradient check:",check,flush=True)
    rows=[];curves=[];stats=[]
    for seed in SEEDS:
        # distinct split seeds and identical features/labels across h for paired comparisons
        base=seed*10000
        tests={h:bundle([graph(h,base+300+i) for i in range(TEST)]) for h in TEST_H}
        for h in TRAIN_H:
            train=bundle([graph(h,base+100+i) for i in range(TRAIN)])
            val=bundle([graph(h,base+200+i) for i in range(VAL)])
            for model in MODELS:
                p,ep,hist=fit(train,val,model,seed)
                hs=TEST_H if h==.6 else [h]
                for ht in hs:
                    acc,f1=score(p,tests[ht],model)
                    rows.append(dict(seed=seed,model=model,train_h=h,test_h=ht,accuracy=acc,macro_f1=f1,best_epoch=ep,n_params=sum(a.size for a in p)))
                if h==.6:
                    for e,t,v in hist:
                        curves.append(dict(seed=seed,model=model,epoch=e,train_loss=t,val_loss=v))
            print(f"seed={seed} train_h={h} complete",flush=True)
    save_csv("runs.csv",rows)
    save_csv("training_curves.csv",curves)
    summary=[]
    for h in TRAIN_H:
        for model in MODELS:
            for ht in (TEST_H if h==.6 else [h]):
                sel=[r for r in rows if r["train_h"]==h and r["test_h"]==ht and r["model"]==model]
                a=np.array([r["accuracy"] for r in sel]);f=np.array([r["macro_f1"] for r in sel])
                summary.append(dict(model=model,train_h=h,test_h=ht,acc_mean=a.mean(),acc_sd=a.std(ddof=1),f1_mean=f.mean(),f1_sd=f.std(ddof=1),n=len(sel)))
    save_csv("summary.csv",summary)
    meta=dict(n=N,classes=K,feature_dim=D,mean_degree=DEG,train_graphs=TRAIN,val_graphs=VAL,test_graphs=TEST,seeds=SEEDS,epochs=EPOCHS,lr=LR,
              train_h=TRAIN_H,test_h=TEST_H,gradient_check_max_abs_error=check,elapsed_s=time.perf_counter()-start,
              python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__)
    (OUT/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("Finished:",meta,flush=True)

if __name__=="__main__": main()
