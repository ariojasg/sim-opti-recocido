import pandas as pd, numpy as np
from scipy.stats import spearmanr
c=pd.read_pickle('cargas.pkl'); u=pd.read_pickle('u.pkl')
c=c[c.t_sat.between(400,700)].copy(); c['ext']=(c.t_sat>490).astype(int); base=c.ext.mean()
print(f'cargas válidas (400-700 min): {len(c)} | extendidas (>490): {c.ext.sum()} = {100*base:.1f} %')
c['min_p']=c.filter(regex='^esp_p').min(axis=1)
c['hora']=c.fecha.dt.hour; c['dia']=c.fecha.dt.dayofweek; c['semana']=c.fecha.dt.isocalendar().week.astype(int); c['mes']=c.fecha.dt.month
c['T_sat_v']=c.T_sat.where(c.T_sat>0)
print('\n-- numéricas: correlación spearman con el tiempo de saturación (rho, p) y con "extendida"')
nums=['peso_carga','n','alto','ancho_med','ancho_max','ancho_min','esp_med','esp_min','esp_max','od_med','od_max','peso_max','red_med','n_aceros','t_std','t_neto','T_sat_v']+[f'{k}_p{p}' for p in (1,2,3,4) for k in ('ancho','esp','peso')]
res=[]
for v in nums:
    m=c[v].notna(); r,p=spearmanr(c[v][m],c.t_sat[m]); r2,p2=spearmanr(c[v][m],c.ext[m]); res.append((v,r,p,r2,p2,m.sum()))
res=pd.DataFrame(res,columns=['variable','rho_tsat','p','rho_ext','p_ext','n']).sort_values('p')
print(f'(con {len(res)} pruebas, umbral Bonferroni p < {0.05/len(res):.4f})'); print(res.head(12).round(4).to_string(index=False))
rng=np.random.default_rng(0)
def chi(g,y):
    t=pd.DataFrame({'g':g,'y':y}).groupby('g').y.agg(['sum','size']); p=y.mean(); e=t['size']*p
    return (((t['sum']-e)**2)/(e*(1-p))).sum()
def categoria(nombre,g,minn=15):
    g=g.astype(str); obs=chi(g.values,c.ext.values)
    perm=np.array([chi(rng.permutation(g.values),c.ext.values) for _ in range(2000)])
    t=c.groupby(g).ext.agg(['mean','size']); t=t[t['size']>=minn].sort_values('mean')
    print(f'{nombre:22s} p={(perm>=obs).mean():.4f} | % extendidas en niveles con n>={minn}: de {100*t["mean"].min():.0f} % ({t.index[0]}, n={t["size"].iat[0]}) a {100*t["mean"].max():.0f} % ({t.index[-1]}, n={t["size"].iat[-1]})')
print('\n-- categóricas (prueba de permutación)')
for v in ['acero','familia','horno','base','enfriador','mes','semana','dia','hora']: categoria(v,c[v])
print('\n-- ¿la carga CONTIENE cierto acero o familia? (% extendidas con vs sin)')
filas=[]
for col in ('acero','familia'):
    for val,nc in u[u.carga.isin(c.index)].groupby(col).carga.nunique().items():
        if nc>=15:
            has=c.index.isin(u[u[col]==val].carga); a=c.ext[has].mean(); b=c.ext[~has].mean() if (~has).any() else np.nan
            obs=abs(a-b); perm=[]
            for _ in range(2000):
                h2=rng.permutation(has); perm.append(abs(c.ext[h2].mean()-c.ext[~h2].mean()))
            filas.append((col,val,int(has.sum()),100*a,100*b,(np.array(perm)>=obs).mean()))
print(pd.DataFrame(filas,columns=['tipo','valor','cargas con','% ext con','% ext sin','p']).sort_values('p').round(4).to_string(index=False))
# agrupamiento en el tiempo
s=c.sort_values('fecha'); print(f'\n-- ¿vienen en rachas? P(extendida | la anterior en el tiempo lo fue)={100*s.ext[s.ext.shift()==1].mean():.0f} % vs {100*s.ext[s.ext.shift()==0].mean():.0f} % si no lo fue')
for eq in ('horno','base'):
    prev=s.groupby(eq).ext.shift(); print(f'   mismo {eq}: {100*s.ext[prev==1].mean():.0f} % vs {100*s.ext[prev==0].mean():.0f} %')
d=c.groupby(c.fecha.dt.date).ext.agg(['mean','size']); d=d[d['size']>=4]
print('   por día (n>=4): días con 0 % ext:',int((d['mean']==0).sum()),'| días con >=60 % ext:',int((d['mean']>=0.6).sum()),'de',len(d))
w=c.groupby(c.fecha.dt.to_period('W')).ext.mean()*100; print('   % extendidas por semana:',w.round(0).astype(int).tolist())
# la duración extra frente al tiempo neto
from sklearn.linear_model import HuberRegressor
X=np.c_[c.peso_carga/1000,(c.t_sat-480)]; k=c.t_neto<4000
h=HuberRegressor(alpha=0,max_iter=2000).fit(X[k],c.t_neto[k]); print(f'\nNeto ≈ {h.intercept_:.0f} + {h.coef_[0]:.1f}*t + {h.coef_[1]:.2f}*(saturación-480)')
c.to_pickle('csat.pkl')
