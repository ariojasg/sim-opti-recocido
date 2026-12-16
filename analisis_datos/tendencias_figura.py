"""Cifras de la regla 'lámina más delgada a la segunda posición' y figura f12. Uso: DATOS=<.pkl> python tendencias_figura.py"""
import os, sys, itertools, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim_cargas as S, probar_acomodo as A
D = os.environ['DATOS']; M = pd.read_pickle(f'{D}/matriz_pos.pkl'); cargas = {c['carga']: c for c in S.cargas_cs()}
res = []
for c, m in M.items():
    b = cargas[c]['bobinas']; n = len(b); act = tuple(range(n)); lim = max(A.inversion(b, act), 0.05) + 1e-9
    P = [o for o in itertools.permutations(range(n)) if A.inversion(b, o) <= lim]; t = {o: max(m[o[q], q] for q in range(n)) for o in P}
    i = int(np.argmin([x[1] for x in b])); cand = [(sum(o[q] != q for q in range(n)), A.inversion(b, o), o) for o in P if o[1] == i]
    o = min(cand)[2] if cand else act
    res.append(dict(carga=c, n=n, act=t[act], mej=min(t.values()), regla=t[o], posible=bool(cand), cambia=o != act, mov=sum(o[q] != q for q in range(n)),
                    uno=min(v for k, v in t.items() if sum(k[q] != q for q in range(n)) <= 2)))
r = pd.DataFrame(res); r.to_csv(f'{HERE}/resultados/orden_regla_delgada.csv', index=False)
for nm, col in (('optimo', 'mej'), ('un intercambio (el mejor)', 'uno'), ('regla delgada a 2', 'regla')):
    gB = r.act - r[col]; gA = np.maximum(8, r.act) - np.maximum(8, r[col])
    print(f'{nm:28s} B {gB.sum():6.1f} h | A {gA.sum():6.1f} h | cargas que ganan >0.1: {(gB > .1).sum()} | empeoran >0.1: {(gB < -.1).sum()} | >=1 h: {(gB >= 1).sum()}')
x = r[r.cambia]; print('regla: aplicable', r.posible.sum(), '| ya cumplida', (r.posible & ~r.cambia).sum(), '| no permitida', (~r.posible).sum(), '| cambia orden', len(x), '| de ellas, un solo intercambio', (x.mov == 2).sum())
g = x.act - x.regla; print('  entre las que cambia: media %.3f mediana %.3f | mejoran>0.1 %d | sin cambio %d | empeoran>0.1 %d | peor caso %.2f h' % (g.mean(), g.median(), (g > .1).sum(), (g.abs() <= .1).sum(), (g < -.1).sum(), g.min()))
# conductividad radial del modelo a 500 °C según el espesor
G = S.G; eps, tan, bb = S.parametros_contacto(None); mat = G['ACERO_1006']
for esp in (0.5, 0.77, 1.0, 1.52, 2.0):
    s = esp / 1000; lz = np.interp(500, np.arange(0, 900, 100), mat['lambda']); T = 773.15
    Rr = (2 - eps) / (4 * (1 - G['psi']) * eps * G['sigma'] * T ** 3); Rg = bb / ((1 - G['psi']) * np.interp(500, G['_T_tab_C'], G['_lam_tab'])); Rd = G['sigma_p'] * G['psi'] ** -0.94 / (1.13 * lz * tan)
    print(f'  espesor {esp} mm -> lambda_r a 500 C = {(s + bb) / (s / lz + 1 / (1 / Rr + 1 / Rg + 1 / Rd)):.2f} W/mK (axial {lz:.1f})')
# ---------- figura ----------
plt.rcParams.update({'font.size': 11, 'axes.titleweight': 'bold', 'axes.grid': True, 'grid.alpha': .3, 'savefig.dpi': 170, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, n, col in ((axs[0], 4, '#1f5f99'), (axs[1], 5, '#e07b00')):
    X = np.stack([m for m in M.values() if len(m) == n]).reshape(-1, n); v = (X - X.mean(1, keepdims=True)).mean(0)
    bars = ax.bar(np.arange(1, n + 1), v, color=col); ax.bar_label(bars, fmt='%+.2f', padding=2); ax.axhline(0, color='black', lw=.8); ax.set_ylim(-1.5, 1.5)
    ax.set_xticks(np.arange(1, n + 1)); ax.set_xlabel('Posición (1 = abajo)'); ax.set_ylabel('Diferencia contra el promedio de posiciones (h)'); ax.set_title(f'Cargas de {n} bobinas')
tab = pd.read_csv(f'{HERE}/resultados/orden_posiciones.csv'); q = tab[(tab.grupo == 'ganancia>=0.25') & (tab.bobina == 'lámina más delgada')]
pct = {}
for o in ('actual', 'optimo', 'permitidos'):
    z = q[q.orden == o].set_index('n'); w = z.cargas
    pct[o] = [float((z[f'p{p}'].fillna(0) * w).sum() / w.sum()) for p in range(1, 6)]
xx = np.arange(1, 6)
for k, (o, nm, cl) in enumerate((('actual', 'Orden actual', '#999999'), ('permitidos', 'Al azar entre permitidos', '#d9c7a3'), ('optimo', 'Orden óptimo', '#b2182b'))):
    bars = axs[2].bar(xx + (k - 1) * .27, pct[o], .27, color=cl, label=nm)
    if o == 'optimo': axs[2].bar_label(bars, fmt='%.0f', padding=1, fontsize=9)
axs[2].set_ylim(0, 100); axs[2].set_xlabel('Posición (1 = abajo)'); axs[2].set_ylabel('Cargas (%)'); axs[2].set_title('Lámina más delgada'); axs[2].legend(fontsize=9)
fig.tight_layout(); fig.savefig(f'{HERE}/../reporte_latex/figuras/f12_tendencias_orden.png'); plt.close(fig)
print('lamina mas delgada, % por posicion (245 cargas):', {k: [round(a) for a in v] for k, v in pct.items()})
