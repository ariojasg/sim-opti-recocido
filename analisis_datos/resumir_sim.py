import os, sys, numpy as np, pandas as pd
R = sys.argv[1]; DATOS = os.environ['DATOS']
b = pd.read_csv(f'{R}/cargas_base.csv'); bo = pd.read_csv(f'{R}/bobinas_base.csv'); s = pd.read_csv(f'{R}/sensibilidad.csv')
q = lambda x: f"{x.quantile(.05):.0f} | {x.median():.0f} | {x.quantile(.95):.0f}"
for a in (1006, 1010):
    x = b[b.acero == a]
    print(f'== acero {a} (n={len(x)})  [percentil 5 | mediana | 95]')
    print('  frío al inicio de saturación (°C):', q(x.frio_ini), '\n  frío al final de saturación (°C):', q(x.frio_fin), '\n  pico del nodo más frío con enfriamiento:', q(x.pico_frio), '\n  más caliente al final de saturación:', q(x.cal_fin))
    print(f"  cargas con todo >=600 al final: {100*(x.frio_fin>=600).mean():.0f} % | >=635: {100*(x.frio_fin>=635).mean():.0f} % | pico frío >=635: {100*(x.pico_frio>=635).mean():.0f} % | >=650: {100*(x.pico_frio>=650).mean():.0f} % | Z600>=1: {100*(x.Z600_min>=1).mean():.0f} % | Z650>=1: {100*(x.Z650_min>=1).mean():.0f} %")
x = b[b.acero == 1006].copy(); x['sat'] = pd.cut(x.t_sat_h, [6.5, 8.17, 8.9, 10.1, 11.7], labels=['~8 h', '8.2-8.9', '9-10 h', '10-11.7'])
print('\n-- 1006, por número de bobinas'); print(x.groupby('n')[['frio_ini', 'frio_fin', 'pico_frio']].median().round(0).assign(cargas=x.groupby('n').size(), sat_h=x.groupby('n').t_sat_h.mean().round(2)))
print('-- por saturación registrada'); print(x.groupby('sat', observed=False)[['frio_ini', 'frio_fin']].median().round(0).assign(cargas=x.groupby('sat', observed=False).size()))
print('bobina limitante (% de cargas):', {n: g.bobina_fria.value_counts(normalize=True).mul(100).round(0).astype(int).sort_index().to_dict() for n, g in x.groupby('n')})
print('dispersión entre cargas del frío final (desv. est.):', round(x.frio_fin.std(), 1), '°C')
print(f"horas extra asignadas vs frío predicho a 8 h: spearman = {x.t_sat_h.corr(x.frio_ini, method='spearman'):+.2f}")
c = pd.read_pickle(f'{DATOS}/cargas.pkl'); x = x.join(c[['peso_carga']], on='carga')
print(f"correlación (spearman) con Tiempo Neto: peso {x.peso_carga.corr(x.t_neto_h, method='spearman'):+.2f} | frío al inicio de saturación (modelo) {x.frio_ini.corr(x.t_neto_h, method='spearman'):+.2f}")
res = x.t_neto_h - np.polyval(np.polyfit(x.peso_carga[x.t_neto_h < 66], x.t_neto_h[x.t_neto_h < 66], 1), x.peso_carga)
print(f"  con el error de la recta de peso: {res.corr(x.frio_ini, method='spearman'):+.2f}")
# sensibilidad
print('\n== sensibilidad (muestra de 80 cargas, 1006): cambio respecto a base, mediana; y si se conserva el orden entre cargas')
base = s[s.escenario == 'base'].set_index('carga'); filas = []
for e in s.escenario.unique():
    if e == 'base': continue
    y = s[s.escenario == e].set_index('carga').loc[base.index]
    filas.append(dict(escenario=e, d_frio_ini=(y.frio_ini - base.frio_ini).median(), d_frio_fin=(y.frio_fin - base.frio_fin).median(),
                      frio_fin_mediana=y.frio_fin.median(), pct_pico_635=100 * (y.pico_frio >= 635).mean(),
                      orden_rho=y.frio_fin.corr(base.frio_fin, method='spearman'), misma_bobina_pct=100 * (y.bobina_fria == base.bobina_fria).mean()))
f = pd.DataFrame(filas); f.to_csv(f'{R}/resumen_sensibilidad.csv', index=False); print(f.round(2).to_string(index=False))
print('base: frío final mediana', round(base.frio_fin.median(), 1), '| % pico frío >=635:', round(100 * (base.pico_frio >= 635).mean()))
# contraste con ensayos
d = pd.read_pickle(f'{DATOS}/d.pkl')
lab = d.dropna(subset=['ys', 'el']).drop_duplicates(['mat', 'id_lab']); lab = lab[(lab.familia == 'CS') & (lab.ys < 60)]
m = lab.merge(bo[bo.acero_sim == 1006][['carga', 'pos', 'frio_fin', 'pico_frio', 'Z600_min']], on=['carga', 'pos'])
m = m.groupby(['carga', 'pos', 'acero'], as_index=False)[['ys', 'el', 'esp', 'frio_fin', 'pico_frio', 'elong_temple', 'ancho']].mean()
m['bin'] = pd.qcut(m.esp, 8, labels=False, duplicates='drop')
for col in ['ys', 'el', 'frio_fin', 'elong_temple', 'ancho']:
    m[col + '_r'] = m[col] - m.groupby(['acero', 'bin'])[col].transform('mean')
m = m[m.groupby(['acero', 'bin']).ys.transform('size') >= 5]
rng = np.random.default_rng(0); ids = m.carga.unique(); grupos = {k: g for k, g in m.groupby('carga')}
muestras = [pd.concat([grupos[k] for k in rng.choice(ids, len(ids))]) for _ in range(500)]
print(f'\n== contraste con ensayos CS: bobinas {len(m)}, cargas {len(ids)} (mismo acero y espesor parecido)')
for col, nom in (('ys', 'cedencia'), ('el', 'elongación')):
    rho = m.frio_fin_r.corr(m[col + '_r'], method='spearman')
    bs = [g.frio_fin_r.corr(g[col + '_r'], method='spearman') for g in muestras]
    pend = np.polyfit(m.frio_fin_r, m[col + '_r'], 1)[0] * 10
    print(f'  T fría de la bobina (modelo) vs {nom:10s}: rho={rho:+.3f} [95 %: {np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] | por cada +10 °C: {pend:+.2f}')
print('  rango de T fría modelada dentro de los grupos (desv. est.):', round(m.frio_fin_r.std(), 1), '°C')
print(f"  referencia: temple vs cedencia rho={m.elong_temple_r.corr(m.ys_r, method='spearman'):+.3f} | ancho vs cedencia rho={m.ancho_r.corr(m.ys_r, method='spearman'):+.3f}")
