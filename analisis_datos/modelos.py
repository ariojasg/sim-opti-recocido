import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
c=pd.read_pickle('cargas.pkl').sort_values('fecha')
# 1) forma del tiempo estandar
x,y=c.peso_carga/1000,c.t_std
for gr in (1,2,3):
    p=np.polyfit(x,y,gr); e=y-np.polyval(p,x); print(f'STD = polinomio grado {gr} del peso: MAE {np.abs(e).mean():.1f} min, máx {np.abs(e).max():.0f}')
q=c.groupby((c.peso_carga/5000).round()*5)[['t_std','t_neto']].median().round(0); print(q.T.to_string())
c['dif']=c.t_neto-c.t_std
print('\ncorrelación spearman del ERROR (neto-STD) con:', {k:round(c[k].corr(c.dif,method='spearman'),2) for k in ['peso_carga','n','ancho_med','ancho_max','esp_med','esp_min','od_med','od_max','red_med','alto']})
# 2) predictores: solo información disponible antes del ciclo
c['acero_c']=c.acero.astype('category').cat.codes; c['fam_c']=c.familia.astype('category').cat.codes
geo=['peso_carga','n','alto','ancho_med','ancho_max','ancho_min','esp_med','esp_min','esp_max','od_med','od_max','peso_max','red_med','acero_c','n_aceros','fam_c']+[f'{k}_p{p}' for p in (1,2,3,4,5) for k in ('ancho','esp','peso','od')]
eq=['horno','base']
def evalua(tr,te,feats,tipo,residual):
    Xtr,Xte=c.loc[tr,feats],c.loc[te,feats]
    ytr=c.loc[tr,'t_neto']-(c.loc[tr,'t_std'] if residual else 0)
    keep=c.loc[tr,'t_neto']<4000                        # los extremos se quitan SOLO del ajuste
    if tipo=='gb': mod=HistGradientBoostingRegressor(loss='absolute_error',max_depth=3,learning_rate=0.03,max_iter=300,min_samples_leaf=20,random_state=0)
    elif tipo=='rf': mod=RandomForestRegressor(n_estimators=400,min_samples_leaf=8,max_features=0.5,random_state=0,n_jobs=-1)
    else: mod=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),HuberRegressor(alpha=1.0,max_iter=2000))
    mod.fit(Xtr[keep],ytr[keep]); return mod.predict(Xte)+(c.loc[te,'t_std'] if residual else 0)
def tabla(particiones,nombre):
    casos=[('STD de Ternium',None,None,None),('STD + corrección constante','cte',None,None)]
    for tipo,tn in (('lin','lineal robusto'),('rf','bosque aleatorio'),('gb','boosting')):
        casos+= [(f'{tn}: carga, sin STD',tipo,geo,False),(f'{tn}: corrige STD',tipo,geo+['t_std'],True),(f'{tn}: corrige STD + horno/base',tipo,geo+['t_std']+eq,True)]
    filas=[]
    for nom,tipo,feats,res in casos:
        E=[];Y=[]
        for tr,te in particiones:
            if tipo is None: pred=c.loc[te,'t_std']
            elif tipo=='cte': pred=c.loc[te,'t_std']+(c.loc[tr,'t_neto']-c.loc[tr,'t_std']).median()
            else: pred=evalua(tr,te,feats,tipo,res)
            E+=list(c.loc[te,'t_neto']-pred); Y+=list(c.loc[te,'t_neto'])
        E=np.array(E);Y=np.array(Y); k=Y<4000
        filas.append((nom,np.abs(E).mean(),np.abs(E[k]).mean(),np.median(np.abs(E)),100*(np.abs(E)<=0.05*Y).mean(),np.sqrt(np.mean(E[k]**2))))
    print(f'\n== {nombre} (n evaluadas={len(Y)}) ==')
    print(pd.DataFrame(filas,columns=['predictor','MAE','MAE sin extremos','mediana |err|','% dentro 5%','RMSE sin extremos']).round(1).to_string(index=False))
idx=c.index.values
tabla([(idx[tr],idx[te]) for s in range(3) for tr,te in KFold(5,shuffle=True,random_state=s).split(idx)],'validación cruzada por cargas, 3 repeticiones')
tr=idx[(c.fecha.dt.month<6).values]; te=idx[(c.fecha.dt.month==6).values]
tabla([(tr,te)],'prueba temporal: ajuste marzo-mayo, evaluación junio')
