import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False})
A=[('Lean','#1f86e0','o',(1.89,1.45,2.46),(1.90,1.36,2.65)),('Compact','#43a047','s',(1.86,1.53,2.25),(1.74,1.37,2.22)),('Mid-career','#e53935','^',(1.63,1.36,1.94),(1.62,1.29,2.02)),('Heavyweight','#fb8c00','D',(1.67,1.33,2.11),(1.58,1.31,1.91)),('Veteran','#e0b400','v',(2.01,1.62,2.48),(1.64,1.31,2.05))]
f,ax=plt.subplots(1,2,figsize=(7.08,2.9),gridspec_kw={'width_ratios':[1.25,1]}); a=ax[0]
for i,(n,c,m,x,y) in enumerate(A):
    for (v,lo,hi),dy,fc in((x,-.14,c),(y,.14,'white')): a.errorbar(v,i+dy,xerr=[[v-lo],[hi-v]],color=c,marker=m,mfc=fc,ms=5,capsize=2.5,lw=1.2)
a.axvline(1,color='k',ls=':',lw=1); a.set_yticks(range(5),[q[0] for q in A]); a.invert_yaxis(); a.grid(axis='x',alpha=.3); a.set_xlabel('Odds ratio of winning a medal\nper 10-fold higher GDP')
a.plot([],[],'o',color='#777',label='All events'); a.plot([],[],'o',color='#777',mfc='white',label='Individual events'); a.legend(loc='lower center',bbox_to_anchor=(.45,1),ncol=2,frameon=False)
b=ax[1]; V=[(5.29,3.64,7.70),(.75,.49,1.14),(.83,.66,1.05)]
for i,((v,lo,hi),c,h) in enumerate(zip(V,('#457b9d','#a8dadc','#a8dadc'),('','//','..'))): b.bar(i,v,.62,color=c,hatch=h,edgecolor='k',lw=.7); b.errorbar(i,v,yerr=[[v-lo],[hi-v]],color='k',capsize=4,lw=1.2)
b.axhline(1,color='k',ls=':',lw=1); b.set_xticks(range(3),['NB2\nGDP','NB4\n+ team size','NB5\n+ past medals']); b.set_ylabel('Medal ratio per 10-fold higher GDP'); b.grid(axis='y',alpha=.3); b.set_axisbelow(True)
f.tight_layout(rect=(0,.05,1,1))
for q,l in zip(ax,'AB'): p=q.get_position(); f.text((p.x0+p.x1)/2,.015,f'({l})',ha='center')
f.savefig('figure3.png',dpi=600)
