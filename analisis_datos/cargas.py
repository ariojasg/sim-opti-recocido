import pandas as pd, numpy as np
d=pd.read_pickle('d.pkl'); u=d.drop_duplicates(['carga','mat']).copy()
u['od']=2*np.sqrt((u.peso/(7860*u.ancho/1000))/np.pi+0.254**2)
u['red']=1-u.e_sal/u.e_ent
# masa térmica simple por bobina: (ancho/2)^2 axial y espesor radial de bobina
u['esp_radial']=(u['od']-0.508)/2
a=dict(n=('mat','size'),peso_carga=('peso_carga','first'),alto=('ancho','sum'),ancho_med=('ancho','mean'),ancho_max=('ancho','max'),ancho_min=('ancho','min'),
       esp_med=('esp','mean'),esp_min=('esp','min'),esp_max=('esp','max'),od_med=('od','mean'),od_max=('od','max'),peso_max=('peso','max'),red_med=('red','mean'),
       eradial_max=('esp_radial','max'),acero=('acero',lambda s:s.mode().iat[0]),n_aceros=('acero','nunique'),familia=('familia',lambda s:s.mode().iat[0]),
       t_neto=('t_neto','first'),t_std=('t_std','first'),T_sat=('T_sat','first'),t_sat=('t_sat','first'),horno=('horno','first'),base=('base','first'),enfriador=('enfriador','first'),fecha=('fecha','first'))
c=u.groupby('carga').agg(**a)
for p in (1,2,3,4,5):
    x=u[u.pos==p].set_index('carga')
    for col in ('ancho','esp','peso','od'): c[f'{col}_p{p}']=x[col]
c.to_pickle('cargas.pkl'); u.to_pickle('u.pkl')
