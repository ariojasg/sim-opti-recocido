"""Tendencias de los órdenes óptimos. Requiere matriz_pos.pkl, u.pkl y cargas.pkl en DATOS."""
import os, sys, itertools, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim_cargas as S, probar_acomodo as A
D = os.environ['DATOS']; M = pd.read_pickle(f'{D}/matriz_pos.pkl'); cargas = {c['carga']: c for c in S.cargas_cs()}
fecha = pd.read_pickle(f'{D}/cargas.pkl').fecha
TOL = 0.05   # h: órdenes a menos de 3 min del mejor se consideran equivalentes
def info(cid, m=None, regla=True):
    m = M[cid] if m is None else m; bob = cargas[cid]['bobinas']; n = len(bob); act = tuple(range(n)); lim = max(A.inversion(bob, act), 0.05) + 1e-9
    P = [o for o in itertools.permutations(range(n)) if not regla or A.inversion(bob, o) <= lim]
    t = np.array([max(m[o[p], p] for p in range(n)) for o in P])
    return dict(n=n, bob=bob, P=P, t=t, ia=P.index(act), casi=[o for o, v in zip(P, t) if v <= t.min() + TOL])
atrib = {'mayor diámetro': lambda b: A.diam(b), 'mayor ancho': lambda b: b[0], 'mayor peso': lambda b: b[2], 'lámina más delgada': lambda b: -b[1], 'lámina más gruesa': lambda b: b[1]}
I = {c: info(c) for c in M}
G_ = pd.DataFrame(dict(carga=list(I), n=[v['n'] for v in I.values()], act=[v['t'][v['ia']] for v in I.values()], mej=[v['t'].min() for v in I.values()],
                       permitidos=[len(v['P']) for v in I.values()], equivalentes=[len(v['casi']) for v in I.values()]))
G_['g'] = G_.act - G_.mej
print('ganancia media', round(G_.g.mean(), 3), 'total', round(G_.g.sum(), 1), '| >=0.25:', int((G_.g >= .25).sum()), '>=1:', int((G_.g >= 1).sum()), '| sin ganancia (<0.05):', int((G_.g < .05).sum()))
for lab, sel in (('todas', G_.g > -1), ('ganancia>=0.25', G_.g >= .25)):
    x = G_[sel]; print(lab, 'ordenes equivalentes al mejor: mediana', x.equivalentes.median(), '| % con uno solo', round(100 * (x.equivalentes == 1).mean()), '| permitidos media', round(x.permitidos.mean(), 1))
# ---------- 1. cuánto penaliza cada posición ----------
print('\n== 1. tiempo de una misma bobina según la posición (h respecto a su promedio) y % de bobinas para las que es la peor / mejor')
for n in (4, 5):
    X = np.stack([M[c] for c in M if M[c].shape[0] == n]).reshape(-1, n)
    print(n, 'bobinas | dif media', np.round((X - X.mean(1, keepdims=True)).mean(0), 2).tolist(), '| peor %', np.round(100 * np.bincount(X.argmax(1), minlength=n) / len(X)).tolist(), '| mejor %', np.round(100 * np.bincount(X.argmin(1), minlength=n) / len(X)).tolist())
    print('    rango medio entre mejor y peor posición (h):', round((X.max(1) - X.min(1)).mean(), 2), '| rango medio entre bobinas de una carga, en la misma posición (h):', round(np.mean([np.ptp(M[c], axis=0).mean() for c in M if M[c].shape[0] == n]), 2))
# ---------- 2. quién es la bobina lenta ----------
print('\n== 2. la bobina intrínsecamente más lenta de cada carga (promedio sobre posiciones) coincide con la de...')
for nm, f in atrib.items():
    hit = np.mean([f(I[c]['bob'][int(M[c].mean(1).argmax())]) >= max(f(b) for b in I[c]['bob']) - 1e-9 for c in M])
    azar = np.mean([np.mean([f(b) >= max(f(z) for z in I[c]['bob']) - 1e-9 for b in I[c]['bob']]) for c in M])
    print(f'  {nm:20s} {100*hit:5.1f} %  (al azar {100*azar:.1f} %)')
# ---------- 3. dónde queda cada tipo de bobina ----------
def dist(ids, n, f, cual):
    v = np.zeros(n); k = 0
    for c in ids:
        v_ = I[c]
        if v_['n'] != n: continue
        b = v_['bob']; vals = [f(z) for z in b]; marc = [i for i in range(n) if vals[i] >= max(vals) - 1e-9]
        lista = {'actual': [v_['P'][v_['ia']]], 'optimo': v_['casi'], 'permitidos': v_['P']}[cual]
        w = np.zeros(n)
        for o in lista:
            for p in range(n):
                if o[p] in marc: w[p] += 1 / len(marc) / len(lista)
        v += w; k += 1
    return 100 * v / k, k
atrib2 = dict(atrib); 
print('\n== 3. % por posición (1 = abajo). Los órdenes equivalentes se promedian. "permitidos" = lo que saldría eligiendo al azar entre los permitidos')
tab = []
for lab, ids in (('ganancia>=0.25', G_[G_.g >= .25].carga), ('ganancia>=1', G_[G_.g >= 1].carga)):
    for n in (4, 5):
        for nm in list(atrib) + ['más lenta (según modelo)']:
            for cual in ('actual', 'optimo', 'permitidos'):
                if nm.startswith('más lenta'):
                    v = np.zeros(n); k = 0
                    for c in ids:
                        z = I[c]
                        if z['n'] != n: continue
                        s = int(M[c].mean(1).argmax()); lista = {'actual': [z['P'][z['ia']]], 'optimo': z['casi'], 'permitidos': z['P']}[cual]
                        v += np.bincount([o.index(s) for o in lista], minlength=n) / len(lista); k += 1
                    v = 100 * v / k
                else:
                    v, k = dist(ids, n, atrib[nm], cual)
                tab.append(dict(grupo=lab, n=n, cargas=k, bobina=nm, orden=cual, **{f'p{i+1}': round(v[i]) for i in range(n)}))
tab = pd.DataFrame(tab); tab.to_csv(f'{HERE}/resultados/orden_posiciones.csv', index=False)
for (lab, n), x in tab.groupby(['grupo', 'n'], sort=False):
    print(f'\n[{lab}, {n} bobinas, {x.cargas.iat[0]} cargas]'); print(x.drop(columns=['grupo', 'n', 'cargas']).dropna(axis=1, how='all').to_string(index=False))
# ---------- 4. bobina limitante antes y después; cambio mínimo ----------
def minimo(c):   # entre los equivalentes, el que mueve menos bobinas respecto al actual
    return min(I[c]['casi'], key=lambda o: (sum(o[p] != p for p in range(len(o))), max(M[c][o[p], p] for p in range(len(o)))))
print('\n== 4. posición de la bobina que define el tiempo, y cambio mínimo para llegar a un orden equivalente al mejor (ganancia>=0.25)')
for n in (4, 5):
    ids = G_[(G_.g >= .25) & (G_.n == n)].carga
    pa = [int(np.argmax([M[c][p, p] for p in range(n)])) for c in ids]
    pm = [int(np.argmax([M[c][minimo(c)[p], p] for p in range(n)])) for c in ids]
    lent_mov = []
    cambios = []
    for c in ids:
        o = minimo(c); mv = tuple(p + 1 for p in range(n) if o[p] != p); cambios.append(('intercambio %d-%d' % mv) if len(mv) == 2 else f'mover {len(mv)} bobinas')
        a = int(np.argmax([M[c][p, p] for p in range(n)])); lent_mov.append((a + 1, o.index(a) + 1))
    print(n, 'bobinas,', len(ids), 'cargas | limitante actual %', np.round(100 * np.bincount(pa, minlength=n) / len(pa)).tolist(), '| limitante en el óptimo %', np.round(100 * np.bincount(pm, minlength=n) / len(pm)).tolist())
    print('   cambio mínimo:', (pd.Series(cambios).value_counts(normalize=True) * 100).round().head(7).to_dict())
    print('   la limitante actual pasa de -> a (%):', (pd.Series(lent_mov).value_counts(normalize=True) * 100).round().head(6).to_dict())
# ---------- 5. reglas simples ----------
def aplica(c, f, p):   # la bobina marcada por f va a la posición p con el menor número de movimientos permitido; si no se puede, no se cambia
    z = I[c]; n = z['n']; i = int(np.argmax([f(b) for b in z['bob']])) if f else None
    cand = [(sum(o[q] != q for q in range(n)), A.inversion(z['bob'], o), k) for k, o in enumerate(z['P']) if o[p] == i]
    return z['t'][min(cand)[2]] if cand else z['t'][z['ia']]
def swap(c, a, b):
    z = I[c]; o = list(range(z['n'])); o[a], o[b] = o[b], o[a]; o = tuple(o)
    return z['t'][z['P'].index(o)] if o in z['P'] else z['t'][z['ia']]
ent = G_.carga.map(lambda c: fecha[c].month < 6).values
def eval_(h, sel):
    g = (G_.act.values - h)[sel]; return g.mean(), 100 * g.sum() / G_.g.values[sel].sum(), 100 * np.mean(g > .1), 100 * np.mean(g < -.1)
reglas = []
for n in (4, 5):
    sel_n = (G_.n == n).values
    cands = [(f'{nm} a posición {p+1}', lambda c, f=f, p=p: aplica(c, f, p)) for nm, f in atrib.items() for p in range(n)]
    cands += [(f'intercambiar posiciones {a+1} y {b+1}', lambda c, a=a, b=b: swap(c, a, b)) for a, b in itertools.combinations(range(n), 2)]
    res = []
    for nm, fn in cands:
        h = np.array([fn(c) if I[c]['n'] == n else np.nan for c in G_.carga])
        res.append((nm, *eval_(h, sel_n & ent), *eval_(h, sel_n & ~ent), *eval_(h, sel_n)))
    r = pd.DataFrame(res, columns=['regla', 'ent_h', 'ent_pct_opt', 'ent_mejoran', 'ent_empeoran', 'jun_h', 'jun_pct_opt', 'jun_mejoran', 'jun_empeoran', 'tot_h', 'tot_pct_opt', 'tot_mejoran', 'tot_empeoran']).sort_values('ent_h', ascending=False)
    r.insert(0, 'n', n); reglas.append(r)
    print(f'\n== 5. reglas aplicadas a TODAS las cargas de {n} bobinas (ordenadas por marzo-mayo); ganancia del óptimo = {G_.g[sel_n].mean():.3f} h')
    print(r.head(5)[['regla', 'ent_h', 'ent_pct_opt', 'ent_empeoran', 'jun_h', 'jun_pct_opt', 'jun_empeoran', 'tot_h', 'tot_mejoran', 'tot_empeoran']].round(3).to_string(index=False))
pd.concat(reglas).to_csv(f'{HERE}/resultados/orden_reglas.csv', index=False)
# ---------- 6. probar solo unos pocos candidatos ----------
print('\n== 6. ¿cuánto se captura simulando solo intercambios de dos bobinas?')
h = np.array([min(t for o, t in zip(I[c]['P'], I[c]['t']) if sum(o[q] != q for q in range(I[c]['n'])) <= 2) for c in G_.carga])
print('  un solo intercambio (el mejor de cada carga): %.3f h, %.1f %% del óptimo' % ((G_.act - h).mean(), 100 * (G_.act - h).sum() / G_.g.sum()))
# ---------- 7. qué cargas ganan más ----------
print('\n== 7. rasgos de las cargas según la ganancia')
G_['dif_ancho_mm'] = [np.ptp([b[0] for b in I[c]['bob']]) for c in G_.carga]; G_['dif_esp_mm'] = [np.ptp([b[1] for b in I[c]['bob']]) for c in G_.carga]
G_['dif_peso_t'] = [np.ptp([b[2] for b in I[c]['bob']]) / 1000 for c in G_.carga]; G_['dif_diam_m'] = [np.ptp([A.diam(b) for b in I[c]['bob']]) for c in G_.carga]
G_['lim_pos'] = [int(np.argmax([M[c][p, p] for p in range(I[c]['n'])])) + 1 for c in G_.carga]
G_['grupo'] = pd.cut(G_.g, [-1, .05, .25, 1, 9], labels=['<0.05', '0.05-0.25', '0.25-1', '>=1'], right=False)
print(G_.groupby('grupo', observed=False).agg(cargas=('g', 'size'), cinco=('n', lambda s: 100 * (s == 5).mean()), permitidos=('permitidos', 'mean'), dif_ancho=('dif_ancho_mm', 'median'), dif_esp=('dif_esp_mm', 'median'), dif_peso=('dif_peso_t', 'median'), dif_diam=('dif_diam_m', 'median'), total_h=('g', 'sum')).round(3).to_string())
print('ganancia media según la posición de la limitante actual:'); print(G_.groupby(['n', 'lim_pos']).g.agg(['size', 'mean']).round(3).to_string())
G_.to_csv(f'{HERE}/resultados/orden_por_carga.csv', index=False)
# ---------- 8. sin la regla de diámetro ----------
L = {c: info(c, regla=False) for c in M}; gl = np.array([L[c]['t'][L[c]['ia']] - L[c]['t'].min() for c in G_.carga])
print('\n== 8. sin regla de diámetro: ganancia media %.3f h, total %.0f h (con regla %.3f h, %.0f h)' % (gl.mean(), gl.sum(), G_.g.mean(), G_.g.sum()))
