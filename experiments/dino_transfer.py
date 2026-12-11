#!/usr/bin/env python3
"""Distil a frozen DINOv2 teacher into a standalone MLP using local updates."""
import argparse, csv, json, os, platform
from pathlib import Path
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from transformers import Dinov2Model
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_num_threads(1)
OUT = Path('results/dino'); OUT.mkdir(parents=True, exist_ok=True)

def get_teacher(x, model_path):
    teacher = Dinov2Model.from_pretrained(model_path, local_files_only=True).eval()
    teacher.requires_grad_(False)
    t = torch.from_numpy(x).reshape(-1,1,8,8).repeat(1,3,1,1)
    # DINOv2 uses ImageNet mean and standard deviation.
    t = torch.nn.functional.interpolate(t, size=(56,56), mode='bicubic', align_corners=False).clamp(0,1)
    t = (t - torch.tensor([.485,.456,.406])[None,:,None,None]) / torch.tensor([.229,.224,.225])[None,:,None,None]
    result=[]
    with torch.inference_mode():
        for b in t.split(32): result.append(teacher(pixel_values=b).last_hidden_state[:,0].cpu())
    return torch.cat(result).numpy()

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

def local_student(x, target, seed, epochs=100, shuffled=False, save_path=None):
    """Two-factor delta Hebbian rule: ΔW ∝ pre × (clamped target − post).

    Hidden targets are a fixed random projection of teacher activity; output
    targets are teacher features. No gradient flows between student layers.
    """
    gen=torch.Generator().manual_seed(seed)
    X=torch.tensor(x); T=torch.tensor(target)
    if shuffled: T=T[torch.randperm(len(T),generator=gen)]
    w1=torch.randn(64,256,generator=gen)*0.08; b1=torch.zeros(256)
    w2=torch.randn(256,384,generator=gen)*0.04; b2=torch.zeros(384)
    projection=torch.randn(384,256,generator=gen)/np.sqrt(384)
    H=torch.tanh(T @ projection * .5)
    for _ in range(epochs):
        for idx in torch.randperm(len(X),generator=gen).split(64):
            a=X[idx]; h=torch.tanh(a@w1+b1); z=h@w2+b2
            e1=H[idx]-h; e2=T[idx]-z
            w1 += .06 * a.T@e1/len(idx); b1 += .06*e1.mean(0)
            w2 += .04 * h.T@e2/len(idx); b2 += .04*e2.mean(0)
    if save_path is not None:
        np.savez_compressed(save_path, w1=w1.numpy(), b1=b1.numpy(), w2=w2.numpy(), b2=b2.numpy())
    def predict(data):
        with torch.no_grad(): return (torch.tanh(torch.tensor(data)@w1+b1)@w2+b2).numpy()
    return predict

def grad_student(x,target,seed,epochs=100):
    torch.manual_seed(seed); gen=torch.Generator().manual_seed(seed)
    net=torch.nn.Sequential(torch.nn.Linear(64,256),torch.nn.Tanh(),torch.nn.Linear(256,384))
    optim=torch.optim.Adam(net.parameters(),lr=.001)
    X=torch.tensor(x); T=torch.tensor(target)
    for _ in range(epochs):
        for idx in torch.randperm(len(X),generator=gen).split(64):
            loss=torch.nn.functional.mse_loss(net(X[idx]),T[idx]); optim.zero_grad(); loss.backward(); optim.step()
    def predict(data):
        with torch.no_grad(): return net(torch.tensor(data)).numpy()
    return predict

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',default='/tmp/dinov2-small'); ap.add_argument('--teacher-cache',default='/tmp/dino-digits-features.npz'); args=ap.parse_args()
    d=load_digits(); x=(d.data/16).astype('float32'); y=d.target
    if os.path.exists(args.teacher_cache):
        cached=np.load(args.teacher_cache); teacher=cached['features']; assert np.array_equal(cached['images'],x), 'Cache dataset mismatch'
    else:
        teacher=get_teacher(x,args.model); np.savez_compressed(args.teacher_cache,features=teacher,images=x)
    rows=[]
    for seed in range(3):
        train,test=train_test_split(np.arange(len(x)),test_size=.3,random_state=seed,stratify=y)
        mu=teacher[train].mean(0); sd=teacher[train].std(0).clip(min=.05)
        standardized=((teacher-mu)/sd).astype('float32')
        trained=local_student(x[train],standardized[train],seed,save_path=OUT / f"student_seed{seed}.npz")
        shuffled=local_student(x[train],standardized[train],seed,shuffled=True)
        backprop=grad_student(x[train],standardized[train],seed)
        for method in ('hebbian','shuffled_teacher','backprop','pixels','teacher'):
            if method == 'pixels': tr,te=x[train],x[test]; cosine=None
            elif method == 'teacher': tr,te=standardized[train],standardized[test]; cosine=1.0
            else:
                model={'hebbian':trained,'shuffled_teacher':shuffled,'backprop':backprop}[method]
                tr,te=model(x[train]),model(x[test])
                cosine=float((unit(te)*unit(standardized[test])).sum(1).mean())
            # Labels only used for post-hoc probing, not teacher-to-student learning.
            clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500,C=1))
            clf.fit(tr,y[train]); acc=float(accuracy_score(y[test],clf.predict(te)))
            rows.append({'seed':seed,'method':method,'cosine':cosine,'probe_accuracy':acc,'train_samples':len(train),'test_samples':len(test)})
            print(rows[-1],flush=True)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (OUT/'metadata.json').write_text(json.dumps({'teacher':'facebook/dinov2-small','revision':'ed25f3a31f01632728cabb09d1542f84ab7b0056','checkpoint_sha256':'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1','python':platform.python_version(),'torch':torch.__version__,'image_size':56,'seeds':[0,1,2],'epochs':100},indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(10,4)); methods=['hebbian','shuffled_teacher','backprop','pixels','teacher']
    for ax,key,title in zip(axes,['cosine','probe_accuracy'],['Teacher–student feature cosine','Digit probe accuracy']):
        for i,m in enumerate(methods):
            vals=[r[key] for r in rows if r['method']==m and r[key] is not None]
            if vals: ax.bar(i,np.mean(vals),color='steelblue');ax.scatter([i]*len(vals),vals,color='black',s=14,zorder=3)
        ax.set_xticks(range(len(methods)),methods,rotation=35,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_ylim(-.1,1.05)
    fig.tight_layout();fig.savefig(OUT/'transfer.png',dpi=180);fig.savefig(OUT/'transfer.pdf');plt.close(fig)
if __name__=='__main__': main()
