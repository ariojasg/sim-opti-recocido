import pandas as pd, numpy as np
c=pd.read_pickle('cargas.pkl'); u=pd.read_pickle('u.pkl'); d=pd.read_pickle('d.pkl')
c=c[c.t_neto<5000]
print('=== 1) ¿fecha = inicio o fin? Dos cargas seguidas en el mismo equipo no pueden traslaparse')
for eq in ('base','horno','enfriador'):
    s=c.sort_values('fecha'); g=s.groupby(eq)
    hueco=(s.fecha-g.fecha.shift()).dt.total_seconds()/60
    ini=hueco-g.t_neto.shift(); fin=hueco-s.t_neto; m=hueco.notna()
    print(f'{eq:9s} n={m.sum()} | traslapes si fecha=INICIO: {100*(ini[m]<-60).mean():5.1f} % | si fecha=FIN: {100*(fin[m]<-60).mean():5.1f} % | hueco mínimo p1/p5/p50 (h): {np.percentile(hueco[m],[1,5,50])/60}')
# hueco entre fechas consecutivas de la misma base
s=c.sort_values('fecha'); hu=(s.fecha-s.groupby('base').fecha.shift()).dt.total_seconds()/3600
libre_ini=hu-s.groupby('base').t_neto.shift()/60; libre_fin=hu-s.t_neto/60
for n,x in (('inicio',libre_ini),('fin',libre_fin)):
    x=x.dropna(); x2=x[x>-1]
    print(f'si fecha={n}: tiempo libre de base entre cargas (h) p10/p25/p50/p75/p90 = {np.percentile(x2,[10,25,50,75,90]).round(1)}')
print('bases distintas:',c.base.nunique(),'| horas netas totales:',round(c.t_neto.sum()/60),'| periodo (h):',round((c.fecha.max()-c.fecha.min()).total_seconds()/3600))
dias=(c.fecha.max()-c.fecha.min()).total_seconds()/3600
print('ocupación media de bases ≈',f'{100*c.t_neto.sum()/60/(dias*c.base.nunique()):.0f} %')
tm=d.drop_duplicates(['carga']).assign(dt=lambda x:(x.f_temple-x.fecha).dt.total_seconds()/3600).dt
print('temple - fecha (h) p1/p10/p50/p90:',tm.quantile([.01,.1,.5,.9]).round(0).tolist())
