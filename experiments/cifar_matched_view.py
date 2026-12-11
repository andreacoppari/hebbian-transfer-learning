#!/usr/bin/env python3
"""Ablation: teacher and student receive the same 8x8 image information."""
import argparse,csv,hashlib
from pathlib import Path
import numpy as np
import torch
from transformers import Dinov2Model
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from cifar_transfer import data,subset,students,cosine,cka

torch.set_num_threads(1)

def teacher_features(small,model):
    net=Dinov2Model.from_pretrained(model,local_files_only=True).eval().requires_grad_(False)
    t=torch.tensor(small);mu=torch.tensor([.485,.456,.406])[None,:,None,None];sd=torch.tensor([.229,.224,.225])[None,:,None,None]
    result=[]
    with torch.inference_mode():
        for b in t.split(32):
            b=torch.nn.functional.interpolate(b,size=(56,56),mode='bicubic',align_corners=False).clamp(0,1)
            result.append(net(pixel_values=(b-mu)/sd).last_hidden_state[:,0].numpy())
    return np.concatenate(result)

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--model',default='/tmp/dinov2-small');p.add_argument('--cache',default='/tmp/cifar-matched-dino.npz');args=p.parse_args()
    train,yt,test,ytest=data(args.archive); ids=subset(yt,4000,42)
    tr,va=train_test_split(ids,test_size=1000,random_state=43,stratify=yt[ids]);te=subset(ytest,2000,44)
    images=np.concatenate((train[tr],train[va],test[te]));labels=np.concatenate((yt[tr],yt[va],ytest[te]))
    small=torch.nn.functional.interpolate(torch.tensor(images,dtype=torch.float32)/255,size=(8,8),mode='area').numpy()
    digest=hashlib.sha256(small.tobytes()).hexdigest()
    if Path(args.cache).exists():
        cache=np.load(args.cache);assert str(cache['image_hash'])==digest;teacher=cache['teacher']
    else:
        print('Extracting matched-view teacher features',flush=True)
        teacher=teacher_features(small,args.model);np.savez_compressed(args.cache,teacher=teacher,image_hash=digest)
    x=(small.reshape(len(images),-1)-.5).astype('float32'); t=((teacher-teacher[:3000].mean(0))/teacher[:3000].std(0).clip(min=.05)).astype('float32')
    rows=[]
    for seed in range(3):
        for method in ('local','fixed_hidden','backprop','teacher'):
            z=t if method=='teacher' else students(x[:3000],t[:3000],seed,method)(x)
            probe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=1,random_state=seed)).fit(z[:3000],labels[:3000])
            for split,ii in [('validation',slice(3000,4000)),('official_test_subset',slice(4000,None))]:
                row={'seed':seed,'method':method,'split':split,'cosine':cosine(z[ii],t[ii]),'cka':cka(z[ii],t[ii]),'probe_accuracy':float(accuracy_score(labels[ii],probe.predict(z[ii])))}
                rows.append(row);print(row,flush=True)
    out=Path('results/cifar/matched_view.csv')
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
