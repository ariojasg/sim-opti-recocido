import pandas as pd, numpy as np
c=pd.read_pickle('cargas.pkl'); u=pd.read_pickle('u.pkl')
s=c[c.t_neto<5000].copy(); s['ini']=s.fecha-pd.to_timedelta(s.t_neto,unit='m')
for eq in ('horno','base'):
    x=s.sort_values('ini'); g=(x.ini-x.groupby(eq).ini.shift()).dt.total_seconds().div(3600).dropna()
    print(f'inicio a inicio en el mismo {eq} (h): p0.5/p1/p2/p5/p50 = {np.percentile(g,[.5,1,2,5,50]).round(1)}')
u=u[u.carga.isin(s.index)].join(s[['ini']],on='carga')
u['clase_ancho']=pd.cut(u.ancho,[0,850,960,1100,1200,1260,1400],labels=['<=850','851-960','961-1100','1101-1200','1201-1260','>1260'])
print('\nbobinas por clase de ancho (%):',u.clase_ancho.value_counts(normalize=True).sort_index().mul(100).round(1).to_dict())
dia=u.set_index('ini').resample('D').size(); dia=dia.iloc[5:-5]
print(f'bobinas por día: media {dia.mean():.0f}, desv {dia.std():.0f}, coef. var {dia.std()/dia.mean():.2f} (Poisson daría {1/np.sqrt(dia.mean()):.2f})')
print('autocorrelación del conteo diario a 1,2,7,14 días:',[round(dia.autocorr(k),2) for k in (1,2,7,14)])
print('media por día de la semana (0=lun):',dia.groupby(dia.index.dayofweek).mean().round(0).to_dict())
w=pd.crosstab(u.ini.dt.to_period('W'),u.clase_ancho,normalize='index').iloc[1:-1]*100
print('\n% semanal por clase de ancho (media, desv, mín, máx):'); print(w.agg(['mean','std','min','max']).round(0).to_string())
# predictibilidad: ¿la mezcla de la semana pasada predice mejor que el promedio histórico?
err_prev=(w-w.shift()).abs().iloc[1:].mean().mean(); err_med=(w-w.expanding().mean().shift()).abs().iloc[1:].mean().mean()
print(f'error al predecir la mezcla semanal (puntos %): con la semana anterior {err_prev:.1f} | con el promedio histórico {err_med:.1f}')
# reglas observadas dentro de cada carga
g=u.sort_values(['carga','pos']).groupby('carga')
dif=lambda col:g[col].agg(lambda x:x.max()-x.min())
for col,nom in (('ancho','ancho mm'),('esp','espesor mm'),('od','diámetro m'),('red','reducción')):
    r=dif(col); print(f'rango dentro de la carga - {nom}: p50 {r.median():.3g} | p95 {r.quantile(.95):.3g}')
def orden(col):
    ab=g[col].first(); ar=g[col].last(); desc=g[col].agg(lambda x:x.is_monotonic_decreasing)
    return f'abajo>=arriba en {100*(ab>=ar).mean():.0f} % | estrictamente de mayor a menor hacia arriba en {100*desc.mean():.0f} %'
for col in ('od','ancho','esp','peso'): print(f'orden {col}: {orden(col)}')
print('cargas que mezclan >1 código de acero:',f'{100*(g.acero.nunique()>1).mean():.0f} %',' | >1 familia:',f'{100*(g.familia.nunique()>1).mean():.0f} %')
u.to_pickle('u_ini.pkl')
