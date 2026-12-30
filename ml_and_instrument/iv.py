import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, statsmodels.api as sm, re, json
import os
D=os.environ.get('OLYMPIC_DATA','../data').rstrip('/')+'/'
a=pd.read_csv(D+'athlete_events.csv'); a=a[(a.Season=='Summer')&(a.Year>=1988)&(a.Sport!='Art Competitions')].copy()
a['NOC']=a.NOC.replace({'YUG':'SRB','SCG':'SRB','FRG':'GER'})
# team events: >1 athlete per NOC-gold or silver on average
g=a[a.Medal.isin(['Gold','Silver'])].groupby(['Year','Event','NOC','Medal']).ID.nunique().groupby(level=[0,1]).mean()
a=a.join((g>1.4).rename('team'),on=['Year','Event']); a['team']=a.team.fillna(False)
a['unit']=np.where(a.team,a.Team.astype(str),a.ID.astype(str))
u=a.drop_duplicates(['Year','Event','NOC','unit']).copy()
m=a.dropna(subset=['Medal']).copy()
m['mu']=np.where(m.team,'T',m.ID.astype(str)); m=m.drop_duplicates(['Year','Event','NOC','Medal','mu'])
sexof=lambda e: 'W' if "Women's" in e else ('M' if "Men's" in e else 'X')
for d in (u,m): d['sex']=d.Event.map(sexof)
def cells(kind):
    for d in (u,m): d['cell']=d.Sport if kind=='sport' else d.Sport+'|'+d.sex
YRS=[1988,1992,1996,2000,2004,2008,2012,2016]
HOST={1988:'KOR',1992:'ESP',1996:'USA',2000:'AUS',2004:'GRE',2008:'CHN',2012:'GBR',2016:'BRA'}
mid=lambda x1,x0: np.where((x1+x0)>0,2*(x1-x0)/np.where(x1+x0>0,x1+x0,1),0)
def build(kind='sportsex',base=None,rng=None):
    cells(kind)
    U=u.groupby(['Year','NOC','cell']).size().unstack(fill_value=0); M=m.groupby(['Year','NOC','cell']).size().unstack(fill_value=0)
    M=M.reindex(columns=U.columns,fill_value=0)
    E=u.groupby(['Year','cell']).Event.nunique().unstack(fill_value=0).reindex(columns=U.columns,fill_value=0)
    rows=[]
    for y0,y1 in zip(YRS[:-1],YRS[1:]):
        A,B=U.loc[y0],U.loc[y1]; MA=M.loc[y0].reindex(A.index,fill_value=0); MB=M.loc[y1].reindex(B.index,fill_value=0)
        T0,T1=A.sum().values,B.sum().values; e0,e1=E.loc[y0].values,E.loc[y1].values; gE=mid(e1,e0)
        alive=(e0>0)
        perm=None
        if rng is not None:
            idx=np.where(alive)[0]; perm=np.arange(len(gE)); perm[idx]=rng.permutation(idx)
        for n in A.index.intersection(B.index):
            if n in('EUN','TCH','URS','GDR','IOA','ROT','IOP') : continue
            x0,x1=A.loc[n].values,B.loc[n].values
            gU=mid(T1-x1,T0-x0); q=gU-gE; gg=gE
            if perm is not None: q=q[perm]; gg=gE[perm]
            src=x0
            if base is not None:
                if (base,n) not in U.index: continue
                src=U.loc[(base,n)].values
            s=src/src.sum(); mm=MA.loc[n].values; sm_=mm/mm.sum() if mm.sum() else np.zeros(len(mm))
            rows.append(dict(NOC=n,Year=y1,Zq=s@q,Ze=s@gg,Zem=sm_@gg,l0=np.log(x0.sum()),l1=np.log(x1.sum()),m0=mm.sum(),m1=MB.loc[n].sum(),
              ms0=100*mm.sum()/MA.values.sum(),ms1=100*MB.loc[n].sum()/MB.values.sum(),host=int(HOST[y1]==n)-int(HOST[y0]==n)))
    d=pd.DataFrame(rows); d['dl']=d.l1-d.l0; d['dm']=np.log1p(d.m1)-np.log1p(d.m0); d['dms']=d.ms1-d.ms0
    d=d.sort_values(['NOC','Year']); d['dm_lag']=d.groupby('NOC').dm.shift(1).where(d.groupby('NOC').Year.shift(1)==d.Year-4)
    return d
def X(d,extra=()):
    c=['Ze','Zem','l0','host',*extra]; W=pd.concat([d[c],pd.get_dummies(d.Year,prefix='y').astype(float)],axis=1); return W
def ols(y,Xm,d,w=None): return sm.WLS(y,Xm,weights=np.ones(len(d)) if w is None else w).fit(cov_type='cluster',cov_kwds={'groups':d.NOC.astype('category').cat.codes})
def est(d,y='dm',w=None,z='Zq'):
    W=X(d); XZ=pd.concat([d[[z]],W],axis=1)
    fs=ols(d.dl,XZ,d,w); rf=ols(d[y],XZ,d,w); F=fs.tvalues[z]**2
    b=rf.params[z]/fs.params[z]
    grid=np.linspace(-10,10,2001); ok=[abs(ols(d[y]-t*d.dl,XZ,d,w).tvalues[z])<1.96 for t in grid[::10]]; g=grid[::10][ok]
    ar=(round(g.min(),2),round(g.max(),2)) if len(g) else None
    o=ols(d[y],pd.concat([d[['dl']],W],axis=1),d,w)
    return dict(n=len(d),countries=d.NOC.nunique(),fs=round(fs.params[z],3),fs_se=round(fs.bse[z],3),F=round(F,1),rf=round(rf.params[z],3),rf_p=round(rf.pvalues[z],3),iv=round(b,2),AR=ar,ols=round(o.params['dl'],3),ols_se=round(o.bse['dl'],3))
if __name__=='__main__':
    chk=u[(u.Year==2016)].groupby('NOC').size(); print('India 2016 units (paper: 88):',chk['IND'],'| total medals',{y:int((m.Year==y).sum()) for y in YRS})
    d0=build(); d=d0[d0.Year>=1996]
    print('Z_quota sd',d.Zq.std().round(3)); print('PRIMARY',est(d)); print('share outcome',est(d,'dms'))
    pl=d.dropna(subset=['dm_lag']); r=ols(pl.dm_lag,pd.concat([pl[['Zq']],X(pl)],axis=1),pl); print('PLACEBO',round(r.params.Zq,3),'p',round(r.pvalues.Zq,3),len(pl))
    po=sm.GLM(d.m1,pd.concat([d[['Zq']],X(d),np.log1p(d.m0).rename('lm0')],axis=1),family=sm.families.Poisson()).fit(cov_type='cluster',cov_kwds={'groups':d.NOC.astype('category').cat.codes}); print('Poisson RF',round(po.params.Zq,3),'p',round(po.pvalues.Zq,3))
    print('Zevents as instrument (invalid, for scale)',est(d.assign(Zx=d.Ze,Ze=0*d.Ze),z='Zx'))
    x=build('sport'); print('sport cells',est(x[x.Year>=1996]))
    x=build(base=1992); print('fixed 1992 shares',est(x[x.Year>=1996]))
    x=d[d.host==0]; print('no hosts',est(x)); x=d[np.exp(d.l0)>=20]; print('>=20 units',est(x)); x=d[d.m0+d.m1>0]; print('ever medal',est(x))
    print('entry weights',est(d,w=np.exp(d.l0)))
    rng=np.random.default_rng(1); f=[];r_=[]
    base_=est.__wrapped__ if hasattr(est,'__wrapped__') else None
    def q(d):
        XZ=pd.concat([d[['Zq']],X(d)],axis=1); return ols(d.dl,XZ,d).params.Zq,ols(d.dm,XZ,d).params.Zq
    t=q(d)
    for _ in range(300):
        x=build(rng=rng); v=q(x[x.Year>=1996]); f.append(v[0]); r_.append(v[1])
    print('permutation p first stage',(1+sum(abs(np.array(f))>=abs(t[0])))/301,'reduced form',(1+sum(abs(np.array(r_))>=abs(t[1])))/301)
    d.to_csv('panel_iv.csv',index=False)
