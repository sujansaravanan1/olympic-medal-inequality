import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, statsmodels.api as sm, re
import iv
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.inspection import permutation_importance
from noc_codes import NOC2ISO as ISO, POST_SOVIET as SB
g=pd.read_csv(iv.D+'gdp.csv').set_index(['Country Code','Year']).Value; p=pd.read_csv(iv.D+'population.csv').set_index(['Country Code','Year']).Value
u,m=iv.u,iv.m; U=u.groupby(['Year','NOC']).size(); M=m.groupby(['Year','NOC']).size(); HOST=dict(iv.HOST)
rows=[]
for y in iv.YRS[1:]:
    for n in U.loc[y].index:
        i=ISO.get(n,n); G,P=g.get((i,y),np.nan),p.get((i,y),np.nan)
        if not(G>0 and P>0): continue
        rows.append(dict(NOC=n,Year=y,medals=M.get((y,n),0),lgdp=np.log(G),lpop=np.log(P),host=int(HOST[y]==n),sb=int(i in SB),lent=np.log(U[(y,n)]),lprev=np.log1p(M.get((y-4,n),0)),lentprev=np.log1p(U.get((y-4,n),0))))
d=pd.DataFrame(rows); d['lgdppc']=d.lgdp-d.lpop; d=d[d.Year>=1996]
SETS={'A structural':['lgdp','lpop','lgdppc','host','sb'],'B + entries':['lgdp','lpop','lgdppc','host','sb','lent'],'C + entries + past':['lgdp','lpop','lgdppc','host','sb','lent','lprev','lentprev']}
rs=0
MOD={'Ridge (log)':(make_pipeline(StandardScaler(),Ridge()),{'ridge__alpha':[.1,1,10,100]}),
'kNN':(make_pipeline(StandardScaler(),KNeighborsRegressor()),{'kneighborsregressor__n_neighbors':[3,5,7,10,15,25],'kneighborsregressor__weights':['uniform','distance']}),
'Decision tree':(DecisionTreeRegressor(random_state=rs),{'max_depth':[2,3,4,5,6,8],'min_samples_leaf':[3,5,10,20]}),
'Random forest':(RandomForestRegressor(200,random_state=rs),{'max_features':[.4,.7,1.0],'min_samples_leaf':[1,3,8]}),
'Gradient boosting':(HistGradientBoostingRegressor(random_state=rs),{'learning_rate':[.03,.1],'max_leaf_nodes':[4,8,16],'max_iter':[100,250]})}
def score(y,h):
    y,h=np.asarray(y,float),np.clip(np.asarray(h,float),0,None); return dict(MAE=abs(y-h).mean(),RMSE=((y-h)**2).mean()**.5,R2=1-((y-h)**2).sum()/((y-y.mean())**2).sum(),R2log=1-((np.log1p(y)-np.log1p(h))**2).sum()/((np.log1p(y)-np.log1p(y).mean())**2).sum())

E=['lent']; F=SETS['B + entries']; A=SETS['A structural']; acc={}; err={}
for ty in (2008,2012,2016):
    tr,te=d[d.Year<ty],d[d.Year==ty]
    for nm,c in (('entries only',E),('both',F)):
        cc=[x for x in c if x!='lgdppc']
        P={'Negative binomial':sm.NegativeBinomial(tr.medals,sm.add_constant(tr[cc],has_constant='add')).fit(disp=0,maxiter=500,method='bfgs').predict(sm.add_constant(te[cc],has_constant='add'))}
        for k,(e,gr) in MOD.items():
            gr={**gr}
            cv=GridSearchCV(e,gr,cv=GroupKFold(5),scoring='neg_mean_squared_error',n_jobs=2).fit(tr[c],np.log1p(tr.medals),groups=tr.NOC); P[k]=pd.Series(np.expm1(cv.predict(te[c])),te.index)
        for k,h in P.items():
            h=h.clip(lower=0); acc.setdefault((k,nm),[]).append(score(te.medals,h)['R2log']); err.setdefault((k,nm),[]).append((np.log1p(te.medals)-np.log1p(h))**2)
rng=np.random.default_rng(0); rows=[]
for k in ['Negative binomial',*MOD]:
    a_,b_=pd.concat(err[(k,'both')]),pd.concat(err[(k,'entries only')]); x=(a_-b_).groupby(d.loc[a_.index].NOC).agg(['sum','size']); v=x.values
    bs=[(lambda q:q[:,0].sum()/q[:,1].sum())(v[rng.integers(0,len(v),len(v))]) for _ in range(2000)]
    rows.append(dict(model=k,entries_only=np.mean(acc[(k,'entries only')]),entries_plus_economics=np.mean(acc[(k,'both')]),diff=v[:,0].sum()/v[:,1].sum(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5)))
r=pd.DataFrame(rows); r.to_csv('ml_entries_only.csv',index=False); print(r.round(4).to_string(index=False)); print(d[A+E].corr().lent.round(2).to_dict())
