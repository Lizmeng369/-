from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from experiment import graph, MODELS, N

OUT=Path(__file__).resolve().parent/"results"
rows=list(csv.DictReader((OUT/"summary.csv").open()))
curves=list(csv.DictReader((OUT/"training_curves.csv").open()))
colors={"MLP":"#758395","GCN":"#245B8F","GraphSAGE":"#D07D36"}
markers={"MLP":"o","GCN":"s","GraphSAGE":"^"}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#243440','axes.edgecolor':'#b9c4cd','xtick.color':'#243440','ytick.color':'#243440','figure.dpi':200})
def save(fig,name):
    fig.savefig(OUT/name,dpi=220,bbox_inches='tight',pad_inches=.12,facecolor='white')
    plt.close(fig)
def accuracy_plot(shift,name):
    fig,ax=plt.subplots(figsize=(7.4,3.05))
    for m in MODELS:
        sel=[r for r in rows if r['model']==m and (float(r['train_h'])==.6 if shift else r['train_h']==r['test_h'])]
        sel.sort(key=lambda r:float(r['test_h']))
        x=np.array([float(r['test_h']) for r in sel]);y=np.array([float(r['acc_mean'])*100 for r in sel])
        sd=np.array([float(r['acc_sd'])*100 for r in sel])
        ax.errorbar(x,y,yerr=sd,label=m,linewidth=2.0,marker=markers[m],capsize=3,color=colors[m],markersize=5)
    if shift:
        ax.axvline(.6,ls='--',lw=1.2,color='#929da5')
        ax.annotate('Training homophily = 0.6',(.605,38),fontsize=9,color='#596775')
    ax.set(xlabel='Test graph edge homophily',ylabel='Accuracy (%)',ylim=(35,103),xticks=[.2,.4,.5,.6,.7,.8,.9] if shift else [.2,.4,.6,.8,.9])
    ax.grid(axis='y',alpha=.2)
    ax.legend(ncol=3,loc='upper left',frameon=False)
    save(fig,name)

def graph_picture():
    fig,axs=plt.subplots(1,3,figsize=(7.4,2.45))
    g0=graph(.2,111);y=g0["y"]
    r=np.random.default_rng(100)
    angles=np.arange(3)*2*np.pi/3+np.pi/2
    xy=np.zeros((N,2))
    for k in range(3):
        ix=np.flatnonzero(y==k)
        phi=r.uniform(0,2*np.pi,len(ix));rad=.42*np.sqrt(r.uniform(0,1,len(ix)))
        xy[ix]=np.c_[np.cos(phi)*rad+np.cos(angles[k])*.64,np.sin(phi)*rad+np.sin(angles[k])*.64]
    for ax,h in zip(axs,[.2,.6,.9]):
        g=graph(h,111);a=g['A'].tocoo();mask=a.row<a.col
        seg=np.stack([xy[a.row[mask]],xy[a.col[mask]]],axis=1)
        cross=y[a.row[mask]]!=y[a.col[mask]]
        ax.add_collection(LineCollection(seg[~cross],colors='#8e9da6',linewidths=.32,alpha=.25))
        ax.add_collection(LineCollection(seg[cross],colors='#c3a082',linewidths=.32,alpha=.12))
        for k,c in enumerate(['#245B8F','#D07D36','#4E8B7A']):
            ax.scatter(*xy[y==k].T,s=7,c=c,edgecolor='white',linewidth=.18)
        ax.set(xlim=(-1.12,1.12),ylim=(-1.12,1.12),aspect='equal',title=f'h = {h:.1f}')
        ax.axis('off')
    fig.tight_layout(pad=.1)
    save(fig,'networks.png')

def training_plot():
    fig,ax=plt.subplots(figsize=(7.4,2.55))
    for m in MODELS:
        yy=[]
        for ep in range(1,121):
            v=[float(r["val_loss"]) for r in curves if r["model"]==m and int(r["epoch"])==ep]
            yy.append(v)
        yy=np.array(yy);x=np.arange(1,121)
        ax.plot(x,yy.mean(1),color=colors[m],lw=1.7,label=m)
        ax.fill_between(x,yy.mean(1)-yy.std(1,ddof=1),yy.mean(1)+yy.std(1,ddof=1),color=colors[m],alpha=.1)
    ax.set(xlabel='Epoch',ylabel='Validation cross-entropy')
    ax.legend(ncol=3,frameon=False);ax.grid(axis='y',alpha=.2)
    save(fig,'training.png')

if __name__=='__main__':
    accuracy_plot(False,'iid.png'); accuracy_plot(True,'shift.png'); graph_picture(); training_plot()
