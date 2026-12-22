"""Create real vector plots from measured metrics, never interpolated statistics."""
import json
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import ROOT
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
colors={'ann':'#587EB7','unmasked':'#D79646','ranked':'#168A84'}
figdir=ROOT/'figures';df=pd.read_csv(ROOT/'metrics/training_history.csv')
for name,rows in df.groupby('model',sort=False):
 fig,ax=plt.subplots(1,2,figsize=(9,3.3))
 ax[0].plot(rows.epoch,rows.train_accuracy*100,'o-',c=colors[name],label='Train (rotating sample)')
 ax[0].plot(rows.epoch,rows.validation_accuracy*100,'s--',c='#384556',label='Validation (fixed subset)')
 ax[0].set(ylabel='Accuracy (%)',xlabel='Epoch')
 ax[1].plot(rows.epoch,rows.train_cross_entropy,'o-',c=colors[name],label='Train cross-entropy')
 ax[1].plot(rows.epoch,rows.validation_cross_entropy,'s--',c='#384556',label='Validation cross-entropy')
 ax[1].set(ylabel='Cross-entropy',xlabel='Epoch')
 for a in ax:a.grid(alpha=.2);a.legend(frameon=False,fontsize=8);a.set_xticks(rows.epoch)
 fig.tight_layout();fig.savefig(figdir/f'{name}_learning_curves.pdf');plt.close(fig)
d=json.loads((ROOT/'metrics/test.json').read_text());cm=np.array(d['confusion_matrix']);norm=cm/np.maximum(cm.sum(1,keepdims=True),1)
fig,ax=plt.subplots(figsize=(9,7.5));z=ax.pcolormesh(norm,cmap='Blues',vmin=0,vmax=1)
for i in range(len(cm)):
 for j in range(len(cm)):
  if cm[i,j]:ax.text(j+.5,i+.5,str(cm[i,j]),ha='center',va='center',fontsize=6,color='white' if norm[i,j]>.5 else '#233347')
ax.set_xticks(np.arange(15)+.5,labels=d['classes'],rotation=60,ha='right');ax.set_yticks(np.arange(15)+.5,labels=d['classes']);ax.invert_yaxis();ax.set(xlabel='Predicted class',ylabel='True class');cb=fig.colorbar(z,ax=ax,label='Row proportion');cb.solids.set_rasterized(False);fig.tight_layout();fig.savefig(figdir/'test_confusion_matrix.pdf');plt.close(fig)
v=pd.read_csv(ROOT/'metrics/validation_comparison.csv')
fig,ax=plt.subplots(figsize=(7.4,3.2));m=['accuracy','macro_f1','weighted_f1','balanced_accuracy'];xs=np.arange(4)
for i,row in v.iterrows():ax.bar(xs+(i-1)*.24,row[m].astype(float)*100,.23,label=row.model,color=colors[row.model])
ax.set_xticks(xs,['Accuracy','Macro F1','Weighted F1','Balanced accuracy']);ax.set(ylabel='Full validation (%)',ylim=(0,100));ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(figdir/'validation_comparison.pdf');plt.close(fig)
