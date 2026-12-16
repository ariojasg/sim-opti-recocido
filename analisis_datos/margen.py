import pandas as pd, numpy as np
from sklearn.linear_model import HuberRegressor
c=pd.read_pickle('cargas.pkl'); u=pd.read_pickle('u.pkl'); d=pd.read_pickle('d.pkl')
W=c.peso_carga/1000
ps=np.polyfit(W,c.t_std,1)
# ajuste exacto de la mayoria
for _ in range(5):
    e=c.t_std-np.polyval(ps,W); k=e.abs()<5; ps=np.polyfit(W[k],c.t_std[k],1)
e=c.t_std-np.polyval(ps,W); print(f'STD ≈ {ps[1]:.0f} + {ps[0]:.2f} * toneladas (min). Cargas a menos de 5 min: {100*(e.abs()<5).mean():.1f} %')
h=HuberRegressor(alpha=0,max_iter=1000).fit(W.values[:,None],c.t_neto); a,bb=h.intercept_,h.coef_[0]
print(f'Neto ≈ {a:.0f} + {bb:.2f} * toneladas (ajuste robusto)')
for t in (55,70,85): print(f'   carga de {t} t: {(a+bb*t)/60:.1f} h -> {t/((a+bb*t)/60):.2f} t/h')
# 1) de donde viene el error
c['dif']=c.t_neto-c.t_std; k=c.dif.abs()<1000
print('\nerror vs saturación (se conoce DESPUÉS del ciclo):')
cat=pd.cut(c.t_sat,[0,470,485,520,570,640,10000],labels=['<470','~480','486-520','521-570','571-640','>640'])
print(c.groupby(cat,observed=False).dif.agg(['size','median']).round(0).T.to_string())
ex=c[k&c.t_sat.between(400,900)]; X=ex.t_sat-480; r2=np.corrcoef(X,ex.dif)[0,1]**2; print(f'   fracción de la varianza del error asociada a la saturación extra: {100*r2:.0f} %')
big=c[c.dif>600]; print(f'cargas con más de 10 h sobre STD: {len(big)} ({100*len(big)/len(c):.1f} %), suman {big.dif.sum()/60:.0f} h; todos los excesos positivos suman {c.dif[c.dif>0].sum()/60:.0f} h; defectos {-c.dif[c.dif<0].sum()/60:.0f} h; horas totales {c.t_neto.sum()/60:.0f}')
# 2) equipos: efecto y si se repite en otra mitad del periodo
rng=np.random.default_rng(0); y=c.dif[k]; m1=(c.fecha<c.fecha.median())[k]
for eq in ('horno','base','enfriador'):
    g=c[eq][k]
    def r2_(gr): return 1-((y-y.groupby(gr).transform('mean'))**2).sum()/((y-y.mean())**2).sum()
    obs=r2_(g); perm=np.array([r2_(pd.Series(rng.permutation(g.values),index=g.index)) for _ in range(500)])
    A=y[m1].groupby(g[m1]).agg(['median','size']); B=y[~m1].groupby(g[~m1]).agg(['median','size']); j=A.join(B,lsuffix='1',rsuffix='2').dropna(); j=j[(j.size1>=8)&(j.size2>=8)]
    tot=y.groupby(g).agg(['median','size']); tot=tot[tot['size']>=15]
    print(f'{eq:9s}: R2={100*obs:.1f}% (al azar {100*perm.mean():.1f}%, p={(perm>=obs).mean():.3f}) | repetibilidad entre mitades r={j.median1.corr(j.median2):+.2f} (n={len(j)}) | medianas (min) de {tot["median"].min():+.0f} a {tot["median"].max():+.0f}')
# 3) margen del armador: cargas por debajo de la capacidad
s=u.groupby('carga').agg(alto=('ancho','sum'),peso=('peso','sum'),n=('mat','size'),fam=('familia','first'),fecha=('fecha','first'))
print('\nalto usado (m): cuantiles',(s.alto/1000).quantile([.1,.25,.5,.75,.9,1]).round(2).tolist(),'| peso (t):',(s.peso/1000).quantile([.1,.25,.5,.75,.9,1]).round(1).tolist())
print(s.groupby('n').agg(cargas=('peso','size'),peso_t=('peso',lambda x:x.median()/1000),alto_m=('alto',lambda x:x.median()/1000)).round(2))
# reempaque heurístico (first-fit decreasing) dentro de cada semana y familia, con límites observados
def empaca(df,Hmax,Wmax,nmax=5):
    cargas=[]
    for _,r_ in df.sort_values('ancho',ascending=False).iterrows():
        mejor=None
        for i,(h_,w_,n_) in enumerate(cargas):
            if h_+r_.ancho<=Hmax and w_+r_.peso<=Wmax and n_<nmax and (mejor is None or cargas[mejor][0]<h_): mejor=i
        if mejor is None: cargas.append([r_.ancho,r_.peso,1])
        else: cargas[mejor]=[cargas[mejor][0]+r_.ancho,cargas[mejor][1]+r_.peso,cargas[mejor][2]+1]
    return cargas
uu=u.copy(); uu['sem']=uu.fecha.dt.to_period('W')
for Hmax,Wmax,et in ((s.alto.max(),s.peso.max(),'límites máximos observados'),(s.alto.quantile(.95),s.peso.quantile(.95),'límites del percentil 95')):
    nuevo=0; peso_h=[]
    for _,gr in uu.groupby(['sem','familia']):
        x=empaca(gr,Hmax,Wmax); nuevo+=len(x)
    act=len(s); tot=uu.peso.sum()/1000
    h_act=(a*act+bb*tot)/60; h_new=(a*nuevo+bb*tot)/60
    print(f'reempaque ({et}: {Hmax/1000:.2f} m, {Wmax/1000:.0f} t): cargas {act} -> {nuevo} ({100*(1-nuevo/act):.1f} % menos) | horas-horno con la recta Neto {h_act:.0f} -> {h_new:.0f} ({100*(1-h_new/h_act):.1f} % menos)')
# 4) propiedades
lab=d.dropna(subset=['ys']).drop_duplicates(['mat','id_lab'])
print('\nensayos:',len(lab),'| cargas con ensayo:',lab.carga.nunique(),'| por familia:',lab.familia.value_counts().to_dict())
cs=lab[(lab.familia=='CS')&(lab.ys<60)]
print('CS: cedencia ksi cuantiles',cs.ys.quantile([.01,.5,.99]).round(1).tolist(),'| elongación %',cs.el.quantile([.01,.5,.99]).round(1).tolist())
print('CS, correlación spearman con cedencia:',{x:round(cs[x].corr(cs.ys,method='spearman'),2) for x in ['t_sat','t_neto','peso_carga','pos','esp','ancho','elong_temple']},'| con T_sat>0:',round(cs[cs.T_sat>0].T_sat.corr(cs[cs.T_sat>0].ys,method='spearman'),2))
print('CS cedencia mediana por posición:',cs.groupby('pos').ys.median().round(1).to_dict(),'n:',cs.pos.value_counts().sort_index().to_dict())
