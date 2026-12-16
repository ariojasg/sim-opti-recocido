import pandas as pd, numpy as np
d=pd.read_excel('/Users/andresriojasgarza/Downloads/Recocido -Tec (1).xlsx',header=1)
d.columns=[str(c).strip() for c in d.columns]
ren={'Material':'mat','TDM- Ancho Entrada':'tdm_ancho_e','TDM- Espesor Entrada':'e_ent','TDM- Peso de Salida':'tdm_peso','TDM- Ancho de Salida':'tdm_ancho_s','TDM- Espesor Salida':'e_sal',
 'RH- Fecha Produccion':'fecha','RH-Eficiencia':'efic','RH-Tiempo Neto carga':'t_neto','RH-Tiempo STD Carga':'t_std','RH- Ancho':'ancho','RH- Espesor':'esp','RH- Peso Entrada':'peso',
 'RH-Familia acero':'familia','RH-Acero':'acero','RH- Base':'base','RH- Carga':'carga','RH- Enfriador':'enfriador','RH- Horno':'horno','RH- Peso Carga':'peso_carga','RH- Posicion':'pos',
 'RH- Práctica':'practica','RH- Temperatura Saturacion':'T_sat','RH- Tiempo Saturacion':'t_sat','RH- Largo':'largo','Fecha Temple':'f_temple','Elongación Temple':'elong_temple',
 'Tensión L - Elongación':'el','Tensión L - Punto de cedencia':'ys','Tensión L - Resistencia':'uts','LAB_CHU_PM - Material Muestreado':'mat_lab','LAB_CHU_PM - ID Muestra NCA':'id_lab'}
d=d.rename(columns=ren)
for c in ['tdm_ancho_e','e_ent','tdm_peso','tdm_ancho_s','e_sal','efic','t_neto','t_std','ancho','esp','peso','base','carga','enfriador','horno','peso_carga','pos','practica','T_sat','t_sat','largo','elong_temple','el','ys','uts']:
    if c in d: d[c]=pd.to_numeric(d[c],errors='coerce')
d.to_pickle('d.pkl')
