"""Two checks quoted in the paper: (1) how the persistence results change with the assumed correlation between Games
(Sections 3.7.4, 4.6.3 and A.5); (2) the test of unexplained medals with a negative binomial tail in place of a z-score
(Sections 3.6.1 and 4.5.1). Run from the repository root."""
import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),'olympic-null'))
import sys,numpy as np,pandas as pd; sys.path.insert(0,'scripts'); sys.path.insert(0,'src')
import robustness_thresholds as r
from scipy.stats import poisson,nbinom
for rho in (0,.1,.2,.3,.4,.5,.6,.8):
    c=r.partial_conjunction(cell=True,method='brown',rho=rho); k=r.partial_conjunction(method='brown',rho=rho,us=(3,5,7))
    print(rho,[x[0] for x in c[5]],'| >=4:',len(c[4]),'| countries>=5',[x[0] for x in k[5]],'>=7',[x[0] for x in k[7]])
from statsmodels.stats.multitest import multipletests
from collections import Counter
A=Counter();B=Counter();low=[]
for y in r.YEARS:
    d=pd.read_csv(f'results/v2/{y}_summer_decomposition.csv'); t=d[d.p_unexplained.notna()].copy()
    x=d[(d.z_unexplained.abs()>1e-3)]; phi=np.median((x.obs-x.E3)**2/(x.E3*x.z_unexplained**2))
    ph=max(phi,1.0001); n=t.E3/(ph-1); up=nbinom.sf(t.obs-1,n,1/ph); lo=nbinom.cdf(t.obs,n,1/ph); t['pt']=np.minimum(1,2*np.minimum(up,lo)); t['qt']=multipletests(t.pt,method='fdr_bh')[1]
    a=t[(t.q_unexplained<.05)&(t.obs>t.E3)]; b=t[(t.qt<.05)&(t.obs>t.E3)]
    for q in a.noc:A[q]+=1
    for q in b.noc:B[q]+=1
    print(y,round(phi,2),'z:',[(s.noc,s.obs,round(s.E3,1),round(s.q_unexplained,3),round(s.qt,3)) for s in a.itertuples()],'tail:',list(b.noc))
print(A.most_common(6),B.most_common(6))
