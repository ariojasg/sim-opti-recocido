"""Saturación y tiempos totales según el peso, y PCA de las características de carga frente a la saturación extendida.
Uso: DATOS=<carpeta .pkl> python hallazgos_presentacion.py   (requiere cargas.pkl, u.pkl y resultados/B_por_carga.csv)"""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.environ['DATOS']; FIG = f'{HERE}/../reporte_latex/figuras'
plt.rcParams.update({'font.size': 11, 'axes.titleweight': 'bold', 'axes.grid': True, 'grid.alpha': .3, 'savefig.dpi': 170, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
u = pd.read_pickle(f'{D}/u.pkl'); c = pd.read_pickle(f'{D}/cargas.pkl'); c = c[c.t_sat.between(400, 700)].copy()
c['peso_t'] = c.peso_carga / 1000
# ---------- tiempos según el peso (cargas con saturación de 478 a 482 min) ----------
k = c[c.t_sat.between(478, 482)].copy()
B = pd.read_csv(f'{HERE}/resultados/B_por_carga.csv').set_index('carga'); k = k.join(B.req_actual)
k['rango'] = pd.cut(k.peso_t, [0, 60, 65, 70, 75, 80, 100])
print('cargas', len(k), 'peso', round(k.peso_t.min(), 1), round(k.peso_t.max(), 1))
print(k.groupby('rango', observed=False).agg(n=('t_sat', 'size'), sat_min=('t_sat', 'median'), std_h=('t_std', lambda s: s.median() / 60), neto_h=('t_neto', lambda s: s.median() / 60), modelo_h=('req_actual', 'median')).round(2).to_string())
q = k[k.t_neto < 4000]
for col in ('t_std', 't_neto'): print(col, 'h por 10 t:', round(10 * stats.theilslopes(q[col] / 60, q.peso_t)[0], 2))
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
axs[0].scatter(k.peso_t, k.t_sat / 60, s=12, alpha=.55, color='#e07b00'); axs[0].set_ylim(0, 12); axs[0].set_title('Saturación registrada'); axs[0].set_ylabel('Saturación (h)')
axs[1].scatter(q.peso_t, q.t_neto / 60, s=12, alpha=.5, color='#1f5f99', label='Tiempo neto'); o = k.sort_values('peso_t'); axs[1].plot(o.peso_t, o.t_std / 60, color='black', lw=1.8, label='Tiempo estándar')
axs[1].set_ylim(25, 55); axs[1].set_title('Tiempo total del ciclo'); axs[1].set_ylabel('Tiempo (h)'); axs[1].legend()
for a in axs: a.set_xlabel('Peso de la carga (t)')
fig.suptitle(f'Cargas con saturación de 478 a 482 min ({len(k)} cargas)', fontweight='bold'); fig.tight_layout(); fig.savefig(f'{FIG}/f10_peso_tiempos.png'); plt.close(fig)
print('puntos de tiempo neto fuera del eje:', int((~(q.t_neto / 60).between(25, 55)).sum()), 'excluidos >=4000 min:', len(k) - len(q))
# ---------- PCA ----------
g = u.groupby('carga'); c = c.join(g.agg(largo=('largo', 'mean'), e_ent=('e_ent', 'mean'))); c['od_dif'] = g.od.agg(lambda s: s.max() - s.min())
num = ['peso_carga', 'peso_max', 'n', 'alto', 'ancho_med', 'ancho_max', 'ancho_min', 'esp_med', 'esp_min', 'esp_max', 'od_med', 'od_max', 'od_dif', 'red_med', 'largo', 'e_ent', 'n_aceros']
X = StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(c[num])); p = PCA().fit(X); Z = p.transform(X); ev = p.explained_variance_ratio_
if p.components_[1][num.index('peso_max')] < 0: Z[:, 1] = -Z[:, 1]
ext = (c.t_sat > 485).astype(int).values
pv = np.array([stats.mannwhitneyu(Z[ext == 1, i], Z[ext == 0, i]).pvalue for i in range(len(num))])
orden = np.argsort(pv); holm = np.empty(len(pv)); holm[orden] = np.minimum(np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv[orden]), 1)
auc = stats.mannwhitneyu(Z[ext == 1, 1], Z[ext == 0, 1]).statistic / (ext.sum() * (1 - ext).sum())
print('PCA n', len(c), 'var 4 comp %', round(100 * ev[:4].sum(), 1), 'PC2 var %', round(100 * ev[1], 1), 'AUC PC2', round(auc, 3), 'p Holm PC2', round(holm[1], 3), 'componentes con Holm<0.05:', (np.where(holm < .05)[0] + 1).tolist())
print('R2 t_sat con todos los componentes', round(sum(np.corrcoef(Z[:, i], c.t_sat)[0, 1] ** 2 for i in range(len(num))), 3))
c['cuarto'] = pd.qcut(Z[:, 1], 4, labels=False); c['ext'] = ext
t = c.groupby('cuarto').agg(cargas=('ext', 'size'), extendidas=('ext', 'mean'), bobinas=('n', 'mean'), ancho=('ancho_med', 'mean'), peso=('peso_t', 'mean')); print(t.round(3).to_string())
for m, x in c.groupby(c.fecha.dt.month): print('mes', m, 'extendidas % cuarto bajo/alto', round(100 * x[x.cuarto == 0].ext.mean()), round(100 * x[x.cuarto == 3].ext.mean()))
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
for v, col, nm in ((0, '#999999', 'Estándar'), (1, '#b2182b', 'Extendida')):
    axs[0].scatter(Z[ext == v, 0], Z[ext == v, 1], s=12, alpha=.55, color=col, label=nm)
axs[0].set_xlabel(f'Componente 1 ({100 * ev[0]:.1f} % de la variación; sin unidades)'); axs[0].set_ylabel(f'Componente 2 ({100 * ev[1]:.1f} %; sin unidades)'); axs[0].set_title('Las cargas se mezclan'); axs[0].legend()
bars = axs[1].bar(['Más bajo', 'Segundo', 'Tercero', 'Más alto'], 100 * t.extendidas, color='#b2182b'); axs[1].bar_label(bars, fmt='%.0f %%'); axs[1].set_ylim(0, 100)
axs[1].set_xlabel('Cuarto según el componente 2'); axs[1].set_ylabel('Cargas extendidas (%)'); axs[1].set_title('Tendencia débil')
fig.tight_layout(); fig.savefig(f'{FIG}/f11_pca.png'); plt.close(fig)
