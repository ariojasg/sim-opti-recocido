"""Escenarios A (mínimo 8 h) y B (saturación ajustada a cada carga). Requiere horas_B.pkl, cargas.pkl y d.pkl en DATOS."""
import os, sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = sys.argv[1]; DATOS = os.environ['DATOS']
x = pd.read_pickle(f'{DATOS}/horas_B.pkl'); U, F, H = x['umbrales'], x['filas'], x['horas']
c = pd.read_pickle(f'{DATOS}/cargas.pkl')
ids = F.carga.unique()
es_actual = F.orden.map(lambda o: list(o) == list(range(len(o)))).values
grupos = F.groupby('carga').indices

def por_umbral(k):
    h = np.where(np.isnan(H[:, k]), np.inf, H[:, k])
    filas = []
    for cid in ids:
        i = grupos[cid]; ia = i[es_actual[i]][0]; ib = i[np.argmin(h[i])]
        filas.append((cid, h[ia], h[ib], F.orden.iat[ib], len(i)))
    t = pd.DataFrame(filas, columns=['carga', 'req_actual', 'req_mejor', 'mejor_orden', 'ordenes_permitidos'])
    t['prog'] = c.t_sat.reindex(t.carga).values / 60.0
    t['n'] = c.n.reindex(t.carga).values
    return t

frac_obs = float((c.t_sat.reindex(ids) <= 490).mean())
frac = np.array([np.mean(np.where(np.isnan(H[es_actual, k]), np.inf, H[es_actual, k]) <= 490 / 60) for k in range(len(U))])
print(f'cargas: {len(ids)} | programadas en <=490 min: {100 * frac_obs:.1f} %')
print('fracción lista en ~8 h según el umbral (°C: %):', {int(u): int(round(100 * f)) for u, f in zip(U[::3], frac[::3])})

def umbral_para(f_obj):
    k = int(np.argmin(np.abs(frac - f_obj)))
    return k, abs(frac[k] - f_obj) <= 0.04

def resumen(k):
    t = por_umbral(k); ok = np.isfinite(t.req_actual) & np.isfinite(t.req_mejor); t = t[ok]
    A_act, A_mej = np.maximum(8, t.req_actual), np.maximum(8, t.req_mejor)
    reB = t.req_actual - t.req_mejor; reA = A_act - A_mej
    aj = t.prog - t.req_actual
    return t, dict(umbral=int(U[k]), listas_8h_pct=100 * frac[k], sin_dato=int((~ok).sum()),
                   req_mediana=t.req_actual.median(), req_p5=t.req_actual.quantile(.05), req_p95=t.req_actual.quantile(.95),
                   piden_menos_8_pct=100 * (t.req_actual < 8).mean(), piden_mas_8_pct=100 * (t.req_actual > 8).mean(),
                   A_extension_actual_h=(A_act - 8).sum(), A_ahorro_orden_h=reA.sum(), A_cargas_que_ganan_pct=100 * (reA > 0.25).mean(),
                   B_ahorro_orden_h=reB.sum(), B_ahorro_orden_medio_h=reB.mean(), B_cargas_que_ganan_pct=100 * (reB > 0.25).mean(),
                   B_ajuste_recorta_h=aj.clip(lower=0).sum(), B_ajuste_agrega_h=(-aj).clip(lower=0).sum(), B_ajuste_neto_h=aj.sum(),
                   B_total_neto_h=(t.prog - t.req_mejor).sum())

filas = []
for nombre, f_obj in (('50 % listas en 8 h', .50), ('calibrado a la base', frac_obs), ('90 % listas en 8 h', .90), ('95 % listas en 8 h', .95)):
    k, ok = umbral_para(f_obj); _, r = resumen(k); r = dict(calibracion=nombre + ('' if ok else ' (fuera de la malla)'), **r); filas.append(r)
cal = pd.DataFrame(filas); cal.to_csv(f'{R}/B_calibraciones.csv', index=False)
print('\n=== según cómo se calibre el criterio (totales en horas de saturación para las cargas analizadas) ===')
print(cal.set_index('calibracion').T.to_string(float_format=lambda v: f'{v:,.1f}'))

k0, _ = umbral_para(frac_obs); t, r0 = resumen(k0)
t.to_csv(f'{R}/B_por_carga.csv', index=False)
print(f'\n=== detalle con el umbral calibrado: {int(U[k0])} °C ===')
g = t.req_actual - t.req_mejor
print(f'ganancia por reordenar (B): media {g.mean():.2f} h | mediana {g.median():.2f} | p75 {g.quantile(.75):.2f} | p90 {g.quantile(.9):.2f} | máx {g.max():.2f}')
top = g.sort_values(ascending=False); n20 = int(0.2 * len(top))
print(f'el 20 % de cargas con más ganancia concentra {100 * top.iloc[:n20].sum() / top.sum():.0f} % del ahorro')
print(t.assign(g=g, gA=np.maximum(8, t.req_actual) - np.maximum(8, t.req_mejor)).groupby('n')[['req_actual', 'req_mejor', 'g', 'gA', 'ordenes_permitidos']].mean().round(2).assign(cargas=t.groupby('n').size()).to_string())
print(f'cargas sin otro orden permitido: {100 * (t.ordenes_permitidos == 1).mean():.0f} %')
print(f'\n¿coincide con lo que programó Ternium?  spearman requerido-vs-programado = {t.req_actual.corr(t.prog, method="spearman"):+.3f}')
ext = t.prog > 490 / 60; pide = t.req_actual > 490 / 60
print(f'  de las extendidas por Ternium, el modelo pide >8 h en {100 * pide[ext].mean():.0f} % ; de las no extendidas, en {100 * pide[~ext].mean():.0f} %')

# estabilidad de la ganancia por orden ante el umbral
est = []
for k in range(0, len(U), 3):
    tt, r = resumen(k); est.append((int(U[k]), r['listas_8h_pct'], r['B_ahorro_orden_medio_h'], r['A_ahorro_orden_h'], r['B_ajuste_neto_h'], r['sin_dato']))
est = pd.DataFrame(est, columns=['umbral', 'listas_8h_pct', 'B_orden_medio_h', 'A_orden_total_h', 'B_ajuste_neto_h', 'sin_dato']); est.to_csv(f'{R}/B_por_umbral.csv', index=False)
print('\n=== por umbral ==='); print(est.round(2).to_string(index=False))
# ¿el mejor orden se mantiene al cambiar el umbral?
base_orden = t.set_index('carga').mejor_orden
for du in (-5, 5):
    k = int(np.clip(k0 + du, 0, len(U) - 1)); tk = por_umbral(k).set_index('carga')
    h = np.where(np.isnan(H[:, k]), np.inf, H[:, k]); perd = []
    for cid, o in base_orden.items():
        i = grupos[cid]; j = i[[F.orden.iat[a] == o for a in i]][0]
        v = h[j] - tk.req_mejor[cid]
        if np.isfinite(v): perd.append(v)
    print(f'orden elegido a {int(U[k0])} °C usado con {int(U[k])} °C: pierde en promedio {np.mean(perd):.2f} h frente a re-optimizar')

# contraste con ensayos: si el modelo y el criterio fueran correctos, las cargas con falta de saturación saldrían más duras
d = pd.read_pickle(f'{DATOS}/d.pkl'); lab = d.dropna(subset=['ys', 'el']).drop_duplicates(['mat', 'id_lab']); lab = lab[(lab.familia == 'CS') & (lab.ys < 60)]
lab = lab.merge(t[['carga', 'req_actual', 'prog']], on='carga'); lab['falta'] = lab.req_actual - lab.prog
m = lab.groupby(['carga', 'acero'], as_index=False)[['ys', 'el', 'esp', 'falta']].mean()
m['bin'] = pd.qcut(m.esp, 8, labels=False, duplicates='drop'); m = m[m.groupby(['acero', 'bin']).ys.transform('size') >= 5].copy()
for col in ('ys', 'el', 'falta'): m[col + '_r'] = m[col] - m.groupby(['acero', 'bin'])[col].transform('mean')
rng = np.random.default_rng(0); gr = {k: g for k, g in m.groupby('carga')}; cid = np.array(list(gr))
bs = [pd.concat([gr[k] for k in rng.choice(cid, len(cid))]) for _ in range(500)]
print(f'\n=== contraste con ensayos (cargas: {len(cid)}) | falta = requerido - programado')
for col, nom, esperado in (('ys', 'cedencia', 'positiva'), ('el', 'elongación', 'negativa')):
    rho = m.falta_r.corr(m[col + '_r'], method='spearman'); v = [b.falta_r.corr(b[col + '_r'], method='spearman') for b in bs]
    q1, q4 = m.falta_r.quantile([.25, .75]); dif = m[m.falta_r >= q4][col + '_r'].mean() - m[m.falta_r <= q1][col + '_r'].mean()
    print(f'  {nom:10s}: rho={rho:+.3f} [95 %: {np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}] (se esperaría {esperado}) | cuarto con más falta menos cuarto con menos: {dif:+.2f}')

fig, ax = plt.subplots(2, 2, figsize=(14, 10))
bins = np.arange(0, 20.5, 0.5)
ax[0, 0].hist(t.req_actual.clip(upper=20), bins, alpha=.6, label='orden actual'); ax[0, 0].hist(t.req_mejor.clip(upper=20), bins, alpha=.6, label='mejor orden permitido')
ax[0, 0].axvline(8, color='k', ls='--', label='8 h'); ax[0, 0].set_title(f'Saturación requerida según el modelo ({int(U[k0])} °C)'); ax[0, 0].set_xlabel('h'); ax[0, 0].set_ylabel('cargas'); ax[0, 0].legend()
ax[0, 1].scatter(t.req_actual.clip(upper=20), t.prog + rng.normal(0, .04, len(t)), s=8, alpha=.5); ax[0, 1].plot([3, 12], [3, 12], 'k--', lw=1)
ax[0, 1].set_title('Requerido (modelo) contra programado (Ternium)'); ax[0, 1].set_xlabel('requerido, h'); ax[0, 1].set_ylabel('programado, h')
ax[1, 0].hist(g, np.arange(-0.05, g.max() + 0.2, 0.2), color='tab:green'); ax[1, 0].set_yscale('log'); ax[1, 0].set_title('Ganancia por reordenar cada carga'); ax[1, 0].set_xlabel('h'); ax[1, 0].set_ylabel('cargas (escala log)')
ax[1, 1].plot(est.umbral, est.B_ajuste_neto_h, 'o-', label='B: ajustar tiempo (neto)'); ax[1, 1].plot(est.umbral, est.B_orden_medio_h * len(t), 's-', label='B: reordenar'); ax[1, 1].plot(est.umbral, est.A_orden_total_h, '^-', label='A: reordenar')
ax[1, 1].axhline(0, color='k', lw=.8); ax[1, 1].axvline(U[k0], color='gray', ls=':'); ax[1, 1].set_title('Horas ahorradas según el umbral elegido'); ax[1, 1].set_xlabel('umbral (°C)'); ax[1, 1].set_ylabel('h en total'); ax[1, 1].legend()
for a in ax.flat: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f'{R}/B_analisis.png', dpi=160)
