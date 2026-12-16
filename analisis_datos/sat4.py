import pandas as pd, numpy as np
c=pd.read_pickle('csat.pkl'); d=pd.read_pickle('d.pkl')
lab=d.dropna(subset=['ys','el','uts']).drop_duplicates(['mat','id_lab'])
lab=lab[(lab.familia=='CS')&(lab.ys<60)&(lab.uts<80)&lab.carga.isin(c.index)].copy()
lab['grupo']=pd.cut(lab.carga.map(c.t_sat),[400,490,535,605,700],labels=['~8 h','8.2-8.9 h','9-10 h','10-11.7 h'])
print('ensayos CS usados:',len(lab),'| cargas:',lab.carga.nunique())
t=lab.groupby('grupo',observed=False).agg(ensayos=('ys','size'),cargas=('carga','nunique'),cedencia=('ys','mean'),resistencia=('uts','mean'),elongacion=('el','mean'),espesor=('esp','median'),temple=('elong_temple','median'))
print(t.round(2).T.to_string())
# diferencia extendida - normal dentro del mismo acero y rango de espesor, con incertidumbre por remuestreo de CARGAS
lab['ext']=(lab.carga.map(c.t_sat)>490).astype(int)
lab['esp_bin']=pd.qcut(lab.esp,5,labels=False)
cg=lab.groupby(['acero','esp_bin','carga','ext'])[['ys','uts','el']].mean().reset_index()
def dif(x,v):
    num=den=0.0
    for _,g in x.groupby(['acero','esp_bin']):
        a=g[g.ext==1][v]; b=g[g.ext==0][v]
        if len(a)>=2 and len(b)>=2:
            w=len(a)*len(b)/(len(a)+len(b)); num+=w*(a.mean()-b.mean()); den+=w
    return num/den
rng=np.random.default_rng(0); cargas=cg.carga.unique(); porc={k:g for k,g in cg.groupby('carga')}
bs=[pd.concat([porc[k] for k in rng.choice(cargas,len(cargas))]) for _ in range(1000)]
print('\ndiferencia (saturación extendida menos ~8 h), mismo acero y espesor parecido [intervalo 95 %]')
for v,n,u_ in (('ys','cedencia','ksi'),('uts','resistencia','ksi'),('el','elongación','puntos %')):
    boot=[dif(b,v) for b in bs]
    print(f'  {n:12s}: {dif(cg,v):+.2f} {u_}  [{np.percentile(boot,2.5):+.2f}, {np.percentile(boot,97.5):+.2f}]  | desviación estándar entre ensayos: {lab[v].std():.1f}')
print('\nposición de las bobinas ensayadas:',lab.pos.value_counts().sort_index().to_dict())
