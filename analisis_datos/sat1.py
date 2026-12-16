import pandas as pd, numpy as np
c=pd.read_pickle('cargas.pkl')
s=c.t_sat
print('cargas',len(c),'| negativas',(s<0).sum(),'| 0-400',s.between(0,400).sum(),'| >700',(s>700).sum())
bins=[-1e9,0,400,470,485,495,505,515,535,545,565,595,605,640,700,900,1e9]
lab=['<0','0-400','400-470','470-485','485-495','495-505','505-515','515-535','535-545','545-565','565-595','595-605','605-640','640-700','700-900','>900']
print(pd.cut(s,bins,labels=lab).value_counts(sort=False).to_string())
print('valores exactos más frecuentes:',s.round(0).value_counts().head(15).to_dict())
c['grupo']=pd.cut(s,[400,490,535,605,700],labels=['~8 h (400-490)','8.2-8.9 h','9-10 h','10-11.7 h'])
t=c.groupby('grupo',observed=False).agg(cargas=('t_sat','size'),peso_t=('peso_carga',lambda x:x.median()/1000),ancho=('ancho_med','median'),espesor=('esp_med','median'),esp_min=('esp_min','median'),od=('od_med','median'),red=('red_med',lambda x:100*x.median()),n=('n','mean'),t_neto_h=('t_neto',lambda x:x.median()/60),t_std_h=('t_std',lambda x:x.median()/60),T_sat=('T_sat',lambda x:x[x>0].median()),sin_T=('T_sat',lambda x:100*(x==0).mean()))
print(t.round(2).T.to_string())
