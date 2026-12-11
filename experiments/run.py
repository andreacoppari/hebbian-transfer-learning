#!/usr/bin/env python3
"""Frozen-encoder, class-disjoint transfer experiments on sklearn digits."""
import json, csv, platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import sklearn, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_num_threads(1)
OUT = Path('results'); OUT.mkdir(exist_ok=True)
SEEDS = range(5)
SHOTS = (1, 5, 20, 100)

def encoder(seed, x, y, train=True):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
    if train:
        model = nn.Sequential(net, nn.Linear(64, 5))
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        X = torch.tensor(x, dtype=torch.float32); Y = torch.tensor(y, dtype=torch.long)
        g = torch.Generator().manual_seed(seed)
        for epoch in range(50):
            for idx in torch.randperm(len(X), generator=g).split(64):
                loss = nn.functional.cross_entropy(model(X[idx]), Y[idx])
                opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

def features(net, x):
    with torch.no_grad(): return net(torch.tensor(x, dtype=torch.float32)).numpy()

def hebb(x, y, xt):
    # Supervised class-clamped Hebbian weights: sum of presynaptic activity
    # times a one-hot postsynaptic teaching signal; normalize by class count.
    w = np.stack([x[y == c].mean(axis=0) for c in range(5)])
    # Squared Euclidean nearest centroid is an affine Hebbian readout.
    return (xt @ w.T - 0.5 * (w*w).sum(axis=1)).argmax(axis=1)

def run():
    d = load_digits(); X = d.data.astype(np.float32)/16; y = d.target
    source = y < 5; target = ~source
    xs, ys = X[source], y[source]; xt, yt = X[target], y[target] - 5
    rows=[]; pre=[]
    for seed in SEEDS:
        # Distinct source validation and target test sets; no target data in pretraining.
        sx, sv, sy, syv = train_test_split(xs, ys, test_size=.25, stratify=ys, random_state=seed)
        tx, testx, ty, testy = train_test_split(xt, yt, test_size=.4, stratify=yt, random_state=seed)
        net=encoder(seed,sx,sy); rnd=encoder(seed,sx,sy,False)
        sf=features(net,sx); svf=features(net,sv)
        source_probe=LogisticRegression(max_iter=1000, C=1).fit(sf,sy)
        pre.append(float(source_probe.score(svf,syv)))
        reps={'pixels':(tx,testx), 'random':(features(rnd,tx),features(rnd,testx)), 'pretrained':(features(net,tx),features(net,testx))}
        rng=np.random.default_rng(seed)
        order={c:rng.permutation(np.flatnonzero(ty==c)) for c in range(5)}
        for shots in SHOTS:
            ids=np.concatenate([order[c][:shots] for c in range(5)])
            for rep,(train,test) in reps.items():
                # Identical samples for all representations and methods.
                for method in ('hebbian_centroid','logistic'):
                    if method == 'hebbian_centroid': pred=hebb(train[ids],ty[ids],test)
                    else: pred=LogisticRegression(max_iter=1000,C=1,random_state=seed).fit(train[ids],ty[ids]).predict(test)
                    rows.append(dict(seed=seed,shots=shots,representation=rep,method=method,accuracy=float(accuracy_score(testy,pred)),n_train=len(ids),n_test=len(testy)))
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary={}
    for shot in SHOTS:
        for rep in ('pixels','random','pretrained'):
            for method in ('hebbian_centroid','logistic'):
                vals=[r['accuracy'] for r in rows if r['shots']==shot and r['representation']==rep and r['method']==method]
                summary[f'{shot}/{rep}/{method}']={'mean':float(np.mean(vals)),'sd':float(np.std(vals,ddof=1)), 'values':vals}
    meta={'seeds':list(SEEDS),'shots':list(SHOTS),'source_validation_accuracy':pre,'versions':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'sklearn':sklearn.__version__,'matplotlib':matplotlib.__version__},'summary':summary}
    (OUT/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(8,5))
    for rep,style in [('pixels',':'),('random','--'),('pretrained','-')]:
        for method,marker in [('hebbian_centroid','o'),('logistic','s')]:
            vals=[summary[f'{s}/{rep}/{method}'] for s in SHOTS]
            ax.errorbar(SHOTS,[v['mean'] for v in vals],yerr=[v['sd'] for v in vals],linestyle=style,marker=marker,capsize=3,label=f'{rep}, {method.replace("_", " ")}')
    ax.set_xscale('log');ax.set_xticks(SHOTS,labels=SHOTS);ax.set_xlabel('Labeled target examples per class');ax.set_ylabel('Target test accuracy');ax.set_ylim(0,1.05);ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'accuracy.png',dpi=180);fig.savefig(OUT/'accuracy.pdf');plt.close(fig)
    print(json.dumps(meta,indent=2))
if __name__ == '__main__': run()
