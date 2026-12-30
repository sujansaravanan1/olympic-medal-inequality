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
out=[];pred={}
for ty in (2008,2012,2016):
    tr,te=d[d.Year<ty],d[d.Year==ty]
    pred[(ty,'-','Same as last Games')]=np.expm1(te.lprev)
    for s,c in SETS.items():
        nb=sm.NegativeBinomial(tr.medals,sm.add_constant(tr[[x for x in c if x!='lgdppc']],has_constant='add')).fit(disp=0,maxiter=500,method='bfgs')
        pred[(ty,s,'Negative binomial')]=nb.predict(sm.add_constant(te[[x for x in c if x!='lgdppc']],has_constant='add'))
        for k,(e,gr) in MOD.items():
            cv=GridSearchCV(e,gr,cv=GroupKFold(5),scoring="neg_mean_squared_error",n_jobs=2).fit(tr[c],np.log1p(tr.medals),groups=tr.NOC)
            pred[(ty,s,k)]=pd.Series(np.expm1(cv.predict(te[c])),te.index)
            if ty==2016 and s[0]=='C': print(k,cv.best_params_)
            if ty==2016 and k=='Decision tree' and s[0]=='B': print(export_text(cv.best_estimator_,feature_names=c,max_depth=3))
            if ty==2016 and k=='Random forest' and s[0] in 'BC':
                pi=permutation_importance(cv.best_estimator_,te[c],np.log1p(te.medals),n_repeats=20,random_state=0); print('RF importance',s,dict(zip(c,pi.importances_mean.round(3))))
for (ty,s,k),h in pred.items(): out.append(dict(test=ty,feat=s,model=k,**score(d.loc[h.index].medals,h)))
r=pd.DataFrame(out); r.to_csv('ml_results.csv',index=False); print(len(d),d.groupby('Year').size().to_dict())
pd.set_option('display.width',200); print(r[r.test==2016].round(3).to_string(index=False)); print(r.groupby(['feat','model'])[['MAE','RMSE','R2','R2log']].mean().round(3).to_string())
# paired country bootstrap, pooled test years, vs best comparators
rng=np.random.default_rng(0); nocs=d.NOC.unique()
def errs(s,k): return pd.concat([ (np.log1p(d.loc[pred[(t,s,k)].index].medals)-np.log1p(np.clip(pred[(t,s,k)],0,None)))**2 for t in (2008,2012,2016)])
L={ (s,k):errs(s,k) for (t,s,k) in pred if t==2016}; idx=d.loc[list(L.values())[0].index].NOC
def boot(a,b):
    x=(L[a]-L[b]).groupby(idx).agg(['sum','size']); v=[(lambda q:q['sum'].sum()/q['size'].sum())(x.sample(frac=1,replace=True,random_state=int(rng.integers(1e9)))) for _ in range(1000)]; return round(x['sum'].sum()/x['size'].sum(),4),np.percentile(v,[2.5,97.5]).round(4)
A,B,C=SETS
for k in ['Negative binomial',*MOD]: print(k,'B-A log MSE',boot((B,k),(A,k)),'| C vs last-Games',boot((C,k),('-','Same as last Games')),'| C vs Ridge C',boot((C,k),(C,'Ridge (log)')) if k!='Ridge (log)' else '')
