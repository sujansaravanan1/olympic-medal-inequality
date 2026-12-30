"""Table 1 (NB1 to NB5), Table 2 (athlete-level odds) and the team-size models of Section 4.4.
Data: 120 Years of Olympic History athletes (data/), official medal table 1996-2016
(olympic-null/data/v2/), World Bank GDP and population. Run from the repository root."""
import os,sys,warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats
ROOT=os.environ.get('REPO','.'); D=ROOT+'/data/'; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from noc_codes import NOC2ISO as ISO, POST_SOVIET as SB
a=pd.read_csv(D+'athlete_events.csv'); s=a[a.Season=='Summer'].copy()
g=pd.read_csv(D+'gdp.csv').set_index(['Country Code','Year']).Value; p=pd.read_csv(D+'population.csv').set_index(['Country Code','Year']).Value
iso=lambda n:ISO.get(n,n)
M=pd.read_csv(ROOT+'/olympic-null/data/v2/olympic_medals_1996_2024.csv')
off=M.groupby(['year','noc']).units.sum()
# Barcelona 1992 medal table (one medal per team event), EUN and IOP credited to each athlete's next NOC
b=s[(s.Year==1992)&s.Medal.notna()].copy(); nxt=s[s.Year>1992].sort_values('Year').groupby('ID').NOC.first()
def prev92():
    """A mixed former-Soviet team medal counts once for each NOC its members next represented."""
    out={}
    for (e,md,n),x in b.groupby(['Event','Medal','NOC']):
        for q in (set(nxt.reindex(x.ID).dropna()) if n in('EUN','IOP') else {n}): out[q]=out.get(q,0)+1
    return out
P92=prev92(); H={1996:'USA',2000:'AUS',2004:'GRE',2008:'CHN',2012:'GBR',2016:'BRA'}; rows=[]
for y,h in H.items():
    for n in sorted(s[s.Year==y].NOC.unique()):
        pv=P92.get(n,0) if y==1996 else off.get((y-4,n),0)
        rows.append(dict(NOC=n,Year=y,medals=int(off.get((y,n),0)),prev=pv,host=int(n==h),sb=int(iso(n) in SB),G=g.get((iso(n),y),np.nan),Pp=p.get((iso(n),y),np.nan),team=s[(s.Year==y)&(s.NOC==n)].ID.nunique()))
d=pd.DataFrame(rows); miss=d[d.G.isna()|d.Pp.isna()]; d=d.dropna().reset_index(drop=True)
d['lg'],d['lp'],d['lt'],d['lprev']=np.log(d.G),np.log(d.Pp),np.log(d.team),np.log1p(d.prev)
F={'NB1':'lg','NB2':'lg+lp+host+sb','NB3':'lg+lp+host+sb+lprev','NB4':'lg+lp+host+sb+lt','NB5':'lg+lp+host+sb+lt+lprev'}
print('n',len(d),d.NOC.nunique(),'missing',len(miss)); R={}
if __name__=='__main__':
    for k,f in F.items():
        m=smf.negativebinomial('medals~'+f+'+C(Year)',d).fit(disp=0,maxiter=2000,cov_type='cluster',cov_kwds={'groups':d.NOC.astype('category').cat.codes}); R[k]=m
        print(k,{v:f"{m.params[v]:.3f} ({m.bse[v]:.3f}) p={m.pvalues[v]:.3g}" for v in f.split('+')},'alpha',round(m.params['alpha'],2),'AIC',round(m.aic,1),'R2',round(m.prsquared,3),'GDPx10',round(10**m.params['lg'],2),np.round(10**m.conf_int().loc['lg'].values,2))
    # athletes
    c=s[(s.Sex=='M')].dropna(subset=['Height','Weight','Age']); c=c.drop_duplicates(['ID','Year'],keep='first').copy()
    won=s[s.Medal.notna()].drop_duplicates(['ID','Year']).set_index(['ID','Year']).index
    X=StandardScaler().fit_transform(c[['Height','Weight','Age']]); km=KMeans(5,n_init=10,random_state=42).fit(X); c['cl']=km.labels_
    c['won']=pd.MultiIndex.from_frame(c[['ID','Year']]).isin(won).astype(int)
    print('clustered',len(c),c.ID.nunique()); ctr=c.groupby('cl')[['Height','Weight','Age']].mean().round(1); print(ctr)
    c=c[c.Year>=1960]; N0=len(c); c['G']=[g.get((iso(n),y),np.nan) for n,y in zip(c.NOC,c.Year)]; c['Pp']=[p.get((iso(n),y),np.nan) for n,y in zip(c.NOC,c.Year)]
    ts=s.groupby(['Year','NOC']).ID.nunique(); c['team']=[ts[(y,n)] for n,y in zip(c.NOC,c.Year)]; c=c.dropna(subset=['G','Pp']); print('linked',len(c),'of',N0,c.NOC.nunique())
    c['lg']=np.log(c.G); c['lt']=np.log(c.team); c['lpc']=np.log(c.G/c.Pp)
    def logit(f,q): return smf.logit(f,q).fit(disp=0,cov_type='cluster',cov_kwds={'groups':q.NOC.astype('category').cat.codes})
    def arch(q):
        m=logit('won~C(cl)+C(cl):lg+C(Year)',q); T=[t for t in m.params.index if ':lg' in t]
        w=m.wald_test([f'{t}={T[0]}' for t in T[1:]],scalar=True); return {int(t.split('[')[1][0]):(round(10**m.params[t],2),*np.round(10**m.conf_int().loc[t].values,2)) for t in T},round(float(w.statistic),1),round(float(w.pvalue),3)
    print('ALL',arch(c))
    m=logit('won~C(cl)+lg+C(Year)',c); print('pooled lg',m.params.lg,m.pvalues.lg); m=logit('won~C(cl)+lg+lt+C(Year)',c); print('+team',m.params[['lg','lt']].round(3).tolist(),m.pvalues[['lg','lt']].tolist())
    m=logit('won~C(cl)+lpc+lt+C(Year)',c); print('pc',m.params.lpc.round(3),m.pvalues.lpc.round(3))
