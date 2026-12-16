"""¿La saturación registrada se comporta como un tiempo programado? Requiere cargas.pkl en DATOS."""
import os, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resultados')
c = pd.read_pickle(os.path.join(os.environ['DATOS'], 'cargas.pkl')).reset_index()
c = c[c.t_sat.between(400, 700)].sort_values('fecha').reset_index(drop=True)
s = c.t_sat; rng = np.random.default_rng(0); NP = 5000
print('cargas', len(c))
print('\n=== 1. forma de la distribución')
for m in (480, 510, 540, 570, 600):
    en = s.between(m - 1.5, m + 0.5).sum(); antes = s.between(m - 11.5, m - 1.5, inclusive='left').sum(); desp = s.between(m + 0.5, m + 10.5, inclusive='right').sum()
    print(f'  alrededor de {m} min: en [{m-1.5}, {m+0.5}] = {en:4d} | 10 min antes = {antes:3d} | 10 min después = {desp:3d}')
nuc = s[s.between(478, 482)]
print(f'  núcleo 478-482 min: n={len(nuc)} ({100*len(nuc)/len(s):.1f} %), mediana {nuc.median():.2f}, p5 {nuc.quantile(.05):.2f}, p95 {nuc.quantile(.95):.2f}, desv {nuc.std():.2f} min')
print('  histograma 478-481.5 cada 0.25 min:', np.histogram(nuc, np.arange(478, 481.6, .25))[0].tolist())
print(f'  tiempo neto, para comparar: desv {c.t_neto[c.t_neto < 4000].std():.0f} min; máx. de cargas en una ventana de 2 min: {max(((c.t_neto >= a) & (c.t_neto < a + 2)).sum() for a in np.arange(1500, 3999))}')
c['grupo'] = np.select([s < 478, s <= 482, s <= 485], ['corta', 'estandar', 'casi'], 'extendida')
print(c.grupo.value_counts().to_dict())
c['ext'] = (s > 485).astype(int)
base = c[c.grupo.isin(['estandar', 'extendida'])]
print('\n=== 2. ¿la extensión depende de qué entra o del equipo? (permutación)')
def chi(g, y):
    t = pd.crosstab(g, y).values.astype(float); e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum(); return ((t - e) ** 2 / e).sum()
def agrupa(x, minimo=15):
    n = x.value_counts(); return x.where(x.map(n) >= minimo, 'otros').astype(str)
c['mes'] = c.fecha.dt.month; c['dia_sem'] = c.fecha.dt.dayofweek; c['turno'] = (c.fecha.dt.hour // 8); c['dia'] = c.fecha.dt.date.astype(str); c['semana'] = c.fecha.dt.isocalendar().week.astype(int)
filas = []
for v in ['horno', 'base', 'enfriador', 'acero', 'familia', 'n', 'T_sat', 'mes', 'semana', 'dia_sem', 'turno', 'dia']:
    g = agrupa(c[v], 15 if v != 'dia' else 1).values; y = c.ext.values; obs = chi(g, y)
    p = (1 + sum(chi(g, rng.permutation(y)) >= obs for _ in range(NP))) / (NP + 1)
    V = np.sqrt(obs / len(y)); tasas = pd.Series(y).groupby(g).mean()
    filas.append((v, len(tasas), V, p, 100 * tasas.min(), 100 * tasas.max()))
for v in ['peso_carga', 'od_med', 'od_max', 'esp_med', 'esp_max', 'ancho_med', 'red_med', 'alto']:
    y = c.ext.values; x = c[v].values; m = ~np.isnan(x)
    auc = stats.mannwhitneyu(x[m & (y == 1)], x[m & (y == 0)]).statistic / ((m & (y == 1)).sum() * (m & (y == 0)).sum())
    p = stats.mannwhitneyu(x[m & (y == 1)], x[m & (y == 0)]).pvalue
    filas.append((v, 0, auc, p, np.nan, np.nan))
t = pd.DataFrame(filas, columns=['variable', 'grupos', 'V_de_Cramer_o_AUC', 'p', 'tasa_min_pct', 'tasa_max_pct'])
# corrección de Holm por pruebas múltiples
o = np.argsort(t.p.values); adj = np.maximum.accumulate((len(t) - np.arange(len(t))) * t.p.values[o]); t['p_holm'] = np.nan; t.loc[o, 'p_holm'] = np.minimum(adj, 1)
print(f'tasa global de extensión: {100*c.ext.mean():.1f} %'); print(t.round(4).to_string(index=False)); t.to_csv(f'{R}/programacion_factores.csv', index=False)
print('\n=== 3. ¿las extensiones se agrupan en el tiempo?')
def pares(df, clave):
    x = df.sort_values('fecha'); prev = x.groupby(clave).ext.shift() if clave else x.ext.shift()
    m = prev.notna(); a = x.ext[m & (prev == 1)].mean(); b = x.ext[m & (prev == 0)].mean(); return a - b, a, b
for clave, nom in ((None, 'carga anterior en la planta'), ('horno', 'anterior del mismo horno'), ('base', 'anterior de la misma base'), ('enfriador', 'anterior del mismo enfriador')):
    d0, a, b = pares(c, clave); nul = []
    for _ in range(2000):
        z = c.copy(); z['ext'] = rng.permutation(z.ext.values); nul.append(pares(z, clave)[0])
    print(f'  {nom:30s}: P(ext | previa ext)={100*a:.1f} %  P(ext | previa normal)={100*b:.1f} %  dif p={(1+sum(abs(v)>=abs(d0) for v in nul))/2001:.4f}')
sem = c.groupby('semana').ext.agg(['mean', 'size']); print('  por semana (% extendidas, cargas):', {int(k): (int(round(100 * r['mean'])), int(r['size'])) for k, r in sem.iterrows()})
print('\n=== 4. ¿el tiempo extra de saturación aparece en el tiempo neto?')
q = c[(c.t_neto < 4000)].copy(); q['exceso'] = q.t_neto - q.t_std; q['extra'] = q.t_sat - 480
for nom, z in (('todas', q), ('solo extendidas y estándar con exceso < 600 min', q[q.exceso.abs() < 600])):
    sl = stats.theilslopes(z.exceso, z.extra); r = stats.linregress(z.extra, z.exceso)
    print(f'  {nom}: pendiente lineal {r.slope:.2f} ± {1.96*r.stderr:.2f} | Spearman {z.extra.corr(z.exceso, method="spearman"):+.2f} | n={len(z)}')
g = q.groupby(pd.cut(q.t_sat, [400, 478, 482, 505, 520, 535, 545, 570, 595, 605, 700]), observed=False).agg(n=('exceso', 'size'), sat=('t_sat', 'median'), exceso_neto=('exceso', 'median'), neto=('t_neto', 'median'), std=('t_std', 'median'), peso=('peso_carga', 'median'))
print(g.round(0).to_string())
print(f'  tiempo estándar según saturación: Spearman {q.t_sat.corr(q.t_std, method="spearman"):+.3f}')
print('\n=== 5. temperatura registrada')
print(c.T_sat.value_counts().head(12).to_dict()); print(c.groupby('grupo').T_sat.apply(lambda x: (x == 0).mean()).round(3).to_dict())
