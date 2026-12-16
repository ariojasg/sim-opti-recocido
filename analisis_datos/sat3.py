import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
c=pd.read_pickle('csat.pkl').sort_values('fecha'); u=pd.read_pickle('u.pkl')
# composicion por carga: cuantas bobinas de cada acero
m=pd.crosstab(u.carga,u.acero); m=m.loc[:,(m>0).sum()>=15]; m.columns=[f'n_{x}' for x in m.columns]; c=c.join(m,on='carga')
carga_f=['peso_carga','n','alto','ancho_med','ancho_max','ancho_min','esp_med','esp_min','esp_max','od_med','od_max','peso_max','red_med','n_aceros','t_std']+[f'{k}_p{p}' for p in (1,2,3,4,5) for k in ('ancho','esp','peso','od')]+list(m.columns)
y=c.ext.values
def modelo(tipo,num,cat):
    pre=ColumnTransformer([('n',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),('c',OneHotEncoder(handle_unknown='ignore',min_frequency=5),cat)])
    clf=RandomForestClassifier(500,min_samples_leaf=10,max_features='sqrt',random_state=0,n_jobs=-1) if tipo=='rf' else LogisticRegression(C=0.1,max_iter=5000)
    return make_pipeline(pre,clf)
conj={'solo la carga (dimensiones, pesos, aceros)':(carga_f,[]),'carga + horno, base, enfriador':(carga_f,['horno','base','enfriador']),'carga + equipos + semana':(carga_f,['horno','base','enfriador','semana'])}
print('AUC: 0.5 = como adivinar; 1 = perfecto.  (proporción extendida %.0f %%)'%(100*y.mean()))
for nom,(num,cat) in conj.items():
    out=[]
    for tipo in ('log','rf'):
        aucs=[]
        for s in range(5):
            p=np.zeros(len(c))
            for tr,te in StratifiedKFold(5,shuffle=True,random_state=s).split(c,y):
                p[te]=modelo(tipo,num,cat).fit(c.iloc[tr],y[tr]).predict_proba(c.iloc[te])[:,1]
            aucs.append(roc_auc_score(y,p))
        tr=(c.mes<6).values; te=~tr
        pt=modelo(tipo,num,cat).fit(c[tr],y[tr]).predict_proba(c[te])[:,1]
        out.append(f"{'logística' if tipo=='log' else 'bosque'}: CV {np.mean(aucs):.2f} | junio {roc_auc_score(y[te],pt):.2f}")
    print(f'{nom:44s} '+'  ||  '.join(out))
# repetibilidad de los efectos entre mitades
med=c.fecha.median(); a=c[c.fecha<med]; b=c[c.fecha>=med]
for v in ('base','horno','enfriador','acero'):
    A=a.groupby(v).ext.agg(['mean','size']); B=b.groupby(v).ext.agg(['mean','size']); j=A[A['size']>=8].join(B[B['size']>=8],lsuffix='1',rsuffix='2',how='inner')
    print(f'repetibilidad {v:9s}: correlación entre mitades de la % extendida r={j.mean1.corr(j.mean2):+.2f} (niveles={len(j)})')
# bobinas casi iguales con saturacion distinta
f=c[['peso_carga','ancho_med','esp_med','od_med','n']].values; Z=(f-f.mean(0))/f.std(0)
vec=[]
for i in range(len(c)):
    dist=np.sqrt(((Z-Z[i])**2).sum(1)); dist[i]=np.inf; mismos=(c.acero.values==c.acero.values[i])
    idx=np.where((dist<0.4)&mismos)[0]
    if len(idx)>=5: vec.append((c.ext.values[i],c.ext.values[idx].mean(),np.ptp(c.t_sat.values[idx])))
v=np.array(vec); print(f'\ncargas con >=5 "gemelas" (mismo acero dominante y dimensiones muy parecidas): {len(v)} | en {100*(v[:,2]>=45).mean():.0f} % de esos grupos la saturación varía 45 min o más')
print(f'  % de gemelas extendidas cuando la carga fue extendida: {100*v[v[:,0]==1,1].mean():.0f} % | cuando no lo fue: {100*v[v[:,0]==0,1].mean():.0f} %')
