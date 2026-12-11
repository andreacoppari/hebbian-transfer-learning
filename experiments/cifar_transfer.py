#!/usr/bin/env python3
"""Natural-image DINO-to-local-student exploratory benchmark.

Uses the official CIFAR-10 test split. See paper/cifar.md for protocol and limits.
"""
import argparse, csv, hashlib, json, pickle, tarfile
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from transformers import Dinov2Model
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_num_threads(1)
OUT=Path('results/cifar'); OUT.mkdir(parents=True,exist_ok=True)

def data(path):
    # Only load the official archive after verifying its published checksum.
    raw=Path(path).read_bytes()
    if hashlib.md5(raw).hexdigest() != 'c58f30108f718f92721af3b95e74349a':
        raise ValueError('CIFAR-10 archive checksum mismatch')
    import io
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as f:
        def read(name):
            v=pickle.load(f.extractfile('cifar-10-batches-py/'+name),encoding='bytes')
            return v[b'data'].reshape(-1,3,32,32),np.array(v[b'labels'])
        batches=[read('data_batch_'+str(i)) for i in range(1,6)]
        return np.concatenate([a for a,b in batches]),np.concatenate([b for a,b in batches]),*read('test_batch')

def subset(labels,n,seed):
    return train_test_split(np.arange(len(labels)),train_size=n,random_state=seed,stratify=labels)[0]

def embeddings(x,path):
    model=Dinov2Model.from_pretrained(path,local_files_only=True).eval().requires_grad_(False)
    t=torch.tensor(x,dtype=torch.float32)/255
    mu=torch.tensor([.485,.456,.406])[None,:,None,None]; sd=torch.tensor([.229,.224,.225])[None,:,None,None]
    result=[]
    with torch.inference_mode():
        for b in t.split(32):
            b=torch.nn.functional.interpolate(b,size=(56,56),mode='bicubic',align_corners=False).clamp(0,1)
            result.append(model(pixel_values=(b-mu)/sd).last_hidden_state[:,0].numpy())
    return np.concatenate(result)

def students(x,t,seed,method,epochs=50):
    gen=torch.Generator().manual_seed(seed); X=torch.tensor(x); T=torch.tensor(t)
    if method=='shuffled': T=T[torch.randperm(len(T),generator=gen)]
    if method=='backprop':
        torch.manual_seed(seed); net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],256),torch.nn.Tanh(),torch.nn.Linear(256,384))
        opt=torch.optim.Adam(net.parameters(),lr=.001)
        for _ in range(epochs):
            for i in torch.randperm(len(X),generator=gen).split(64):
                loss=torch.nn.functional.mse_loss(net(X[i]),T[i]);opt.zero_grad();loss.backward();opt.step()
        return lambda z: net(torch.tensor(z)).detach().numpy()
    w1=torch.randn(x.shape[1],256,generator=gen)*.08;b1=torch.zeros(256)
    w2=torch.randn(256,384,generator=gen)*.04;b2=torch.zeros(384)
    p=torch.randn(384,256,generator=gen)/np.sqrt(384); H=torch.tanh(T@p*.5)
    for _ in range(epochs):
        for i in torch.randperm(len(X),generator=gen).split(64):
            a=X[i];h=torch.tanh(a@w1+b1);z=h@w2+b2;e2=T[i]-z
            if method!='fixed_hidden':
                e1=H[i]-h;w1+=.06*a.T@e1/len(i);b1+=.06*e1.mean(0)
            w2+=.04*h.T@e2/len(i);b2+=.04*e2.mean(0)
    return lambda z:(torch.tanh(torch.tensor(z)@w1+b1)@w2+b2).numpy()

def cosine(a,b):
    return float(np.mean(np.sum(a*b,1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-8)))

def cka(a,b):
    a=a-a.mean(0);b=b-b.mean(0)
    ab=a.T@b; aa=a.T@a;bb=b.T@b
    return float((ab*ab).sum()/np.sqrt((aa*aa).sum()*(bb*bb).sum()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--model',default='/tmp/dinov2-small');p.add_argument('--cache',default='/tmp/cifar-dino.npz');args=p.parse_args()
    train,yt,test,ytest=data(args.archive)
    # Fixed disjoint development, validation, and official-test subsets, selected once.
    ids=subset(yt,4000,42) # Split the stratified subset again.
    tr,va=train_test_split(ids,test_size=1000,random_state=43,stratify=yt[ids]);te=subset(ytest,2000,44)
    images=np.concatenate((train[tr],train[va],test[te])); labels=np.concatenate((yt[tr],yt[va],ytest[te]))
    digest=hashlib.sha256(images.tobytes()).hexdigest()
    if Path(args.cache).exists():
        cache=np.load(args.cache); assert str(cache['image_hash'])==digest, 'cache does not match images'; teacher=cache['teacher']
    else:
        print('Extracting frozen teacher features for 6,000 images',flush=True)
        teacher=embeddings(images,args.model);np.savez_compressed(args.cache,teacher=teacher,image_hash=digest)
    x=(torch.nn.functional.interpolate(torch.tensor(images,dtype=torch.float32)/255,size=(8,8),mode='area').numpy().reshape(len(images),-1)-.5).astype('float32')
    mu=teacher[:3000].mean(0);sd=teacher[:3000].std(0).clip(min=.05);t=((teacher-mu)/sd).astype('float32')
    rows=[]
    for seed in range(3):
        for method in ['local','fixed_hidden','shuffled','backprop','ridge','pixels','teacher']:
            if method=='ridge':
                model=Ridge(alpha=1.0).fit(x[:3000],t[:3000]); z=model.predict(x)
            elif method=='pixels': z=x
            elif method=='teacher': z=t
            else: z=students(x[:3000],t[:3000],seed,method)(x)
            probe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=1,random_state=seed)).fit(z[:3000],labels[:3000])
            for split,ii in [('validation',slice(3000,4000)),('official_test_subset',slice(4000,None))]:
                pred=probe.predict(z[ii]); target=t[ii]
                row={'seed':seed,'method':method,'split':split,'cosine':None if method=='pixels' else cosine(z[ii],target),'cka':cka(z[ii],target),'probe_accuracy':float(accuracy_score(labels[ii],pred))}
                rows.append(row); print(row,flush=True)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (OUT/'metadata.json').write_text(json.dumps({'teacher':'facebook/dinov2-small','revision':'ed25f3a31f01632728cabb09d1542f84ab7b0056','checkpoint_sha256':'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1','archive_md5':'c58f30108f718f92721af3b95e74349a','selected_images_sha256':digest,'n_train':3000,'n_validation':1000,'n_test':2000,'student_input':'8x8 RGB area downsample','teacher_input':'56x56 bicubic','seed_count':3,'epochs':50},indent=2)+'\n')
    methods=['local','fixed_hidden','shuffled','backprop','ridge','pixels','teacher']
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,key,title in zip(axes,['cosine','cka','probe_accuracy'],['Teacher cosine','Linear CKA','Digit class probe accuracy']):
        for j,m in enumerate(methods):
            vals=[r[key] for r in rows if r['method']==m and r['split']=='official_test_subset' and r[key] is not None]
            if vals: ax.bar(j,np.mean(vals),color='steelblue');ax.scatter([j]*len(vals),vals,s=12,color='black',zorder=3)
        ax.set_xticks(range(len(methods)),methods,rotation=40,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_ylim(-.1,1.05)
    axes[-1].set_title('CIFAR-10 class probe accuracy');fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180);fig.savefig(OUT/'comparison.pdf')
if __name__=='__main__': main()
