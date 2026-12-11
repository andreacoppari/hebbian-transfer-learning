#!/usr/bin/env python3
"""Compare pretrained DINO against the same architecture at random initialization."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import torch
from transformers import Dinov2Config, Dinov2Model
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from cifar_transfer import data, subset, students, cka

torch.set_num_threads(1)

def random_features(images, model_dir):
    torch.manual_seed(101)
    net=Dinov2Model(Dinov2Config.from_pretrained(model_dir,local_files_only=True)).eval().requires_grad_(False)
    image=torch.tensor(images,dtype=torch.float32)/255
    mu=torch.tensor([.485,.456,.406])[None,:,None,None];sd=torch.tensor([.229,.224,.225])[None,:,None,None]
    result=[]
    with torch.inference_mode():
        for b in image.split(32):
            b=torch.nn.functional.interpolate(b,size=(56,56),mode='bicubic',align_corners=False).clamp(0,1)
            result.append(net(pixel_values=(b-mu)/sd).last_hidden_state[:,0].numpy())
    return np.concatenate(result)

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--model',default='/tmp/dinov2-small');p.add_argument('--cache',default='/tmp/cifar-random-teacher.npz');args=p.parse_args()
    train,yt,test,ytest=data(args.archive); ids=subset(yt,4000,42)
    tr,va=train_test_split(ids,test_size=1000,random_state=43,stratify=yt[ids]);te=subset(ytest,2000,44)
    images=np.concatenate((train[tr],train[va],test[te]));labels=np.concatenate((yt[tr],yt[va],ytest[te]))
    digest=hashlib.sha256(images.tobytes()).hexdigest()
    if Path(args.cache).exists():
        cache=np.load(args.cache); assert str(cache['image_hash'])==digest; teacher=cache['teacher']
    else:
        print('Extracting random teacher features',flush=True)
        teacher=random_features(images,args.model);np.savez_compressed(args.cache,teacher=teacher,image_hash=digest)
    x=(torch.nn.functional.interpolate(torch.tensor(images,dtype=torch.float32)/255,size=(8,8),mode='area').numpy().reshape(len(images),-1)-.5).astype('float32')
    t=((teacher-teacher[:3000].mean(0))/teacher[:3000].std(0).clip(min=.05)).astype('float32')
    rows=[]
    for seed in range(3):
        for method in ('random_teacher_local','random_teacher','pixels'):
            if method=='random_teacher_local': z=students(x[:3000],t[:3000],seed,'local')(x)
            elif method=='random_teacher': z=t
            else: z=x
            probe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=1,random_state=seed)).fit(z[:3000],labels[:3000])
            for split,ii in [('validation',slice(3000,4000)),('official_test_subset',slice(4000,None))]:
                row={'seed':seed,'method':method,'split':split,'teacher_cka':cka(z[ii],t[ii]),'probe_accuracy':float(accuracy_score(labels[ii],probe.predict(z[ii])))}
                rows.append(row); print(row,flush=True)
    out=Path('results/cifar');out.mkdir(parents=True,exist_ok=True)
    with (out/'random_teacher.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'random_teacher_metadata.json').write_text(json.dumps({'teacher':'untrained Dinov2Model initialized with torch seed 101','image_sha256':digest,'note':'One random teacher initialization; no random teacher feature weights are saved.'},indent=2)+'\n')
if __name__=='__main__':main()
