"""Table 2, individual-events column. An event at a Games is a team event if every medal in it went to
two or more athletes of one NOC, and individual otherwise. Run from the repository root."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from athlete_and_medal_models import *
c=s[(s.Sex=='M')].dropna(subset=['Height','Weight','Age']).drop_duplicates(['ID','Year'],keep='first').copy()
km=KMeans(5,n_init=10,random_state=42).fit(StandardScaler().fit_transform(c[['Height','Weight','Age']])); c['cl']=km.labels_
print(c.groupby('cl')[['Height','Weight','Age']].mean().round(1))
big=s[s.Medal.notna()].groupby(['Year','Event','Medal','NOC']).ID.nunique()
def run(name,team):
    ev=pd.MultiIndex.from_frame(s[['Year','Event']]); si=s[~ev.isin(team)]
    ent=si.drop_duplicates(['ID','Year']).set_index(['ID','Year']).index
    won=si[si.Medal.notna()].drop_duplicates(['ID','Year']).set_index(['ID','Year']).index
    q=c[pd.MultiIndex.from_frame(c[['ID','Year']]).isin(ent)&(c.Year>=1960)].copy()
    q['won']=pd.MultiIndex.from_frame(q[['ID','Year']]).isin(won).astype(int)
    q['G']=[g.get((iso(n),y),np.nan) for n,y in zip(q.NOC,q.Year)]; q['Pp']=[p.get((iso(n),y),np.nan) for n,y in zip(q.NOC,q.Year)]
    ts=s.groupby(['Year','NOC']).ID.nunique(); q['team']=[ts[(y,n)] for n,y in zip(q.NOC,q.Year)]; q=q.dropna(subset=['G','Pp'])
    q['lg']=np.log(q.G);q['lt']=np.log(q.team);q['lpc']=np.log(q.G/q.Pp)
    L=lambda f:smf.logit(f,q).fit(disp=0,maxiter=200,cov_type='cluster',cov_kwds={'groups':q.NOC.astype('category').cat.codes})
    m=L('won~C(cl)+C(cl):lg+C(Year)');T=[t for t in m.params.index if ':lg' in t]
    w=m.wald_test([f'{t}={T[0]}' for t in T[1:]],scalar=True)
    print('\n',name,len(q),'medalists',q.won.sum(),'NOC',q.NOC.nunique());
    for t in T: print(t[6:8],round(10**m.params[t],2),(10**m.conf_int().loc[t]).round(2).tolist())
    print('wald',round(float(w.statistic),1),round(float(w.pvalue),3))
    a=L('won~C(cl)+lg+C(Year)');b=L('won~C(cl)+lg+lt+C(Year)'); print('lg',round(a.params.lg,3),a.pvalues.lg,'-> +team lg',round(b.params.lg,3),round(b.pvalues.lg,3),'lt',round(b.params['lt'],3),b.pvalues['lt'])
mn=big.groupby(['Year','Event']).min(); team=mn[mn>1].index
run('individual events',team)
