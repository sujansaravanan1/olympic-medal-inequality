import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':9})
t=pd.read_csv('ml_results.csv'); t=t.groupby(['feat','model']).R2log.mean(); h=pd.read_csv('ml_heldout_countries.csv').set_index(['feat','model']).R2log
M=['Negative binomial','Ridge (log)','kNN','Decision tree','Random forest','Gradient boosting']; N=['Negative binomial','Ridge regression','k-nearest neighbors','Decision tree','Random forest','Gradient boosting']
S=[('A structural','Economy, population, host, Soviet bloc','#e76f51','o'),('B + entries','+ entries','#457b9d','s'),('C + entries + past','+ entries and previous Games','#2a9d8f','D')]
f,ax=plt.subplots(1,2,figsize=(7.2,3.1),sharey=True)
for j,(a,src) in enumerate(zip(ax,(t,h))):
    for y,m in enumerate(M):
        v=[src[(s[0],m)] for s in S if (s[0],m) in src.index]; a.plot([min(v),max(v)],[y,y],color='#bbb',lw=1.5,zorder=1)
    for s,l,c,mk in S:
        if (s,M[0]) in src.index: a.scatter([src[(s,m)] for m in M],range(6),c=c,marker=mk,s=34,zorder=2,label=l)
    a.grid(axis='x',alpha=.3); a.spines[['top','right']].set_visible(False); a.set_xlabel('Out-of-sample R² (log medals)'); a.set_xlim(.4,1); a.text(.5,-.32,f'({"AB"[j]})',transform=a.transAxes,ha='center')
b=t[('-','Same as last Games')]; ax[0].axvline(b,color='k',ls='--',lw=1,label='Same medals as last Games')
ax[0].set_yticks(range(6),N); ax[0].invert_yaxis(); f.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,fontsize=8); f.tight_layout(rect=(0,0,1,.87)); f.savefig('FigureC1.png',dpi=600)
