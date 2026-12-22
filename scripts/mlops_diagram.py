from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from src.common import ROOT
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
fig,ax=plt.subplots(figsize=(10,6));ax.set(xlim=(0,12),ylim=(0,8));ax.axis('off')
ink='#233449'
def box(x,y,w,h,title,sub,c):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.06,rounding_size=.12',edgecolor=ink,facecolor=c,lw=1))
 ax.text(x+w/2,y+h*.68,title,ha='center',va='center',weight='bold',fontsize=11,color=ink)
 ax.text(x+w/2,y+h*.31,sub,ha='center',va='center',fontsize=8,color=ink)
def arrow(x,y,u,v):ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=13,color=ink,lw=1.3))
box(.3,6.4,3.2,1.1,'CICIDS2017','8 CSVs • SHA-256','#D8E8F6')
box(4.4,6.4,3.2,1.1,'Prepare','clean • dedupe • stratify','#D8E8F6')
box(8.5,6.4,3.2,1.1,'Train-only transform','MI • 16 features • scaling','#D8E8F6')
box(.3,4.5,3.2,1.1,'Git / DVC','data & pipeline versions','#F4E4C6')
box(4.4,4.5,3.2,1.1,'Train & compare','ANN • unmasked • ranked','#D3D8F3')
box(8.5,4.5,3.2,1.1,'MLflow','runs • loss • metrics • weights','#F4E4C6')
box(.3,2.6,3.2,1.1,'Held-out test','15-class metrics • confusion','#D3D8F3')
box(4.4,2.6,3.2,1.1,'FastAPI + Docker','hash-verified classifier','#CDEAE1')
box(8.5,2.6,3.2,1.1,'GitHub Actions','test • train • package','#F4E4C6')
box(.3,.7,3.2,1.1,'Feedback','matched observed labels','#CDEAE1')
box(4.4,.7,3.2,1.1,'Monitoring','PSI • confidence • performance','#F4D7D2')
box(8.5,.7,3.2,1.1,'Human review','investigate before promotion','#F4D7D2')
arrow(3.5,6.95,4.4,6.95);arrow(7.6,6.95,8.5,6.95)
arrow(6,6.4,6,5.6);arrow(3.5,5.05,4.4,5.05);arrow(7.6,5.05,8.5,5.05)
arrow(4.4,4.6,3.5,3.5);arrow(6,4.5,6,3.7);arrow(8.5,3.15,7.6,3.15)
arrow(6,2.6,6,1.8);arrow(3.5,1.25,4.4,1.25);arrow(7.6,1.25,8.5,1.25)
ax.text(6,.15,'Docker and remote CI are configured; local execution evidence is separate.',ha='center',fontsize=8,color='#4B5C70')
fig.tight_layout(pad=.5);fig.savefig(ROOT/'figures/mlops_pipeline.pdf',bbox_inches='tight')
