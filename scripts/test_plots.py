import json
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import ROOT
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
d=json.loads((ROOT/'metrics/ranked_test.json').read_text());cm=np.array(d['confusion_matrix']);norm=cm/np.maximum(cm.sum(1,keepdims=True),1)
fig,ax=plt.subplots(figsize=(9,7.5));z=ax.pcolormesh(norm,cmap='Blues',vmin=0,vmax=1)
for i in range(len(cm)):
 for j in range(len(cm)):
  if cm[i,j]:ax.text(j+.5,i+.5,str(cm[i,j]),ha='center',va='center',fontsize=6,color='white' if norm[i,j]>.5 else '#233347')
ax.set_xticks(np.arange(15)+.5,labels=d['classes'],rotation=60,ha='right');ax.set_yticks(np.arange(15)+.5,labels=d['classes']);ax.invert_yaxis();ax.set(xlabel='Predicted class',ylabel='True class');cb=fig.colorbar(z,ax=ax,label='Row proportion');cb.solids.set_rasterized(False);fig.tight_layout();fig.savefig(ROOT/'figures/ranked_test_confusion_matrix.pdf');plt.close(fig)
v=pd.read_csv(ROOT/'metrics/test_comparison.csv');fig,ax=plt.subplots(figsize=(7.4,3.2));m=['accuracy','macro_f1','weighted_f1','balanced_accuracy'];xs=np.arange(4)
for i,row in v.iterrows():ax.bar(xs+(i-1)*.24,row[m].astype(float)*100,.23,label=row.model,color=['#587EB7','#D79646','#168A84'][i])
ax.set_xticks(xs,['Accuracy','Macro F1','Weighted F1','Balanced accuracy']);ax.set(ylabel='Independent test (%)',ylim=(0,100));ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(ROOT/'figures/test_comparison.pdf')
