"""Entry and medal concentration, 1960-2016, one unit per athlete or team."""
import os, numpy as np, pandas as pd, statsmodels.api as sm
D=os.environ.get('OLYMPIC_DATA','../data').rstrip('/')+'/'
a=pd.read_csv(D+'athlete_events.csv'); a=a[(a.Season=='Summer')&(a.Year>=1960)&(a.Sport!='Art Competitions')].copy()
g=a[a.Medal.isin(['Gold','Silver'])].groupby(['Year','Event','NOC','Medal']).ID.nunique().groupby(level=[0,1]).mean()
a=a.join((g>1.4).rename('team'),on=['Year','Event']); a['team']=a.team.fillna(False).astype(bool)
a['unit']=np.where(a.team,a.Team.astype(str),a.ID.astype(str))
u=a.drop_duplicates(['Year','Event','NOC','unit']); m=a.dropna(subset=['Medal']).copy(); m['mu']=np.where(m.team,'T',m.ID.astype(str)); m=m.drop_duplicates(['Year','Event','NOC','Medal','mu'])
def gini(x): x=np.sort(np.asarray(x,float)); n=len(x); return (2*(np.arange(1,n+1)*x).sum()/(n*x.sum()))-(n+1)/n
R=[]
for y in sorted(a.Year.unique()):
    e=u[u.Year==y].groupby('NOC').size(); w=m[m.Year==y].groupby('NOC').size().reindex(e.index,fill_value=0)
    R.append(dict(Year=y,countries=len(e),events=u[u.Year==y].Event.nunique(),entries=e.sum(),gini_entries=gini(e),gini_medals=gini(w),top10_entries=e.nlargest(10).sum()/e.sum(),top10_medals=w.nlargest(10).sum()/w.sum()))
r=pd.DataFrame(R); r.to_csv('entry_trend.csv',index=False); print(r.round(3).to_string(index=False))
for c in ['gini_entries','gini_medals','top10_entries','top10_medals']:
    f=sm.OLS(r[c],sm.add_constant((r.Year-1960)/10)).fit(); print(c,'per decade',round(f.params.iloc[1],4),f.conf_int().iloc[1].round(4).tolist(),'p',round(f.pvalues.iloc[1],4))
print('corr',r.gini_entries.corr(r.gini_medals).round(3))
print('correlation of Games-to-Games changes',round(r.gini_entries.diff().corr(r.gini_medals.diff()),3))
s=set(u[u.Year==1960].NOC)
for y in (1960,2016): print('entry Gini among countries present in 1960:',y,round(gini(u[(u.Year==y)&u.NOC.isin(s)].groupby('NOC').size()),3))
