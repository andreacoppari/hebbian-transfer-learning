"""Plot the CIFAR teacher-weight and resolution ablations from saved metrics."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('results/cifar')
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
a=read('metrics.csv');b=read('random_teacher.csv');c=read('matched_view.csv')
def values(rows,method):
    return [float(r['probe_accuracy']) for r in rows if r['method']==method and r['split']=='official_test_subset']
groups=[('Pretrained\nteacher',values(a,'teacher')),('Random\nteacher',values(b,'random_teacher')),('Pretrained\nteacher student',values(a,'local')),('Random\nteacher student',values(b,'random_teacher_local')),('Matched-view\nteacher',values(c,'teacher')),('Matched-view\nstudent',values(c,'local'))]
fig,ax=plt.subplots(figsize=(10,4.7))
for i,(label,v) in enumerate(groups):
    ax.bar(i,np.mean(v),color='#457b9d' if i<4 else '#e09f3e');ax.scatter([i]*len(v),v,color='black',s=18,zorder=3)
ax.set_xticks(range(len(groups)),[g[0] for g in groups],rotation=20,ha='right');ax.set_ylabel('Test-set linear-probe accuracy');ax.set_ylim(0,0.8);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(root/'ablations.png',dpi=180);fig.savefig(root/'ablations.pdf');plt.close(fig)
