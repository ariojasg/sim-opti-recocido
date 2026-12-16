"""¿Las tendencias del orden se mantienen con otros repartos de gas? Las 737 cargas, mismos casos de probar_reparto.py.
Uso: DATOS=<carpeta .pkl> python tendencias_repartos.py"""
import os, sys, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim_cargas as S, probar_acomodo as A, matriz_posiciones as MP
from probar_reparto import CASOS
D = os.environ['DATOS']; _H = S.h_por_bobina

def evalua(arg):
    caso, c = arg
    def h_mod(n, esc=1.0):
        z0 = S.G['ZETA']
        if caso.startswith('placas'): S.G['ZETA'] = 1.0
        elif caso.startswith('reparto más'): S.G['ZETA'] = 1.25
        H = _H(n, esc); S.G['ZETA'] = z0
        if caso.startswith('tapa'): H[n - 1, 3] = H[n - 2, 3]
        if caso.startswith('mismo'):
            H[:, 0] = H[:, 0].mean(); H[:, 1] = H[:, 1].mean(); H[:, 3] = H[:, 3].mean(); H[1:, 2] = H[1:, 2].mean()
        return H
    S.h_por_bobina = h_mod
    r = MP.matriz(c); S.h_por_bobina = _H
    return caso, r[0], r[1]

if __name__ == '__main__':
    cargas = S.cargas_cs(); dic = {c['carga']: c for c in cargas}
    with Pool(8) as p:
        res = p.map(evalua, [(k, c) for k in CASOS[1:] for c in cargas], chunksize=4)
    todas = {CASOS[0]: pd.read_pickle(f'{D}/matriz_pos.pkl')}
    for caso, cid, m in res: todas.setdefault(caso, {})[cid] = m
    pd.to_pickle(todas, f'{D}/matriz_pos_repartos.pkl')
    P = {c: [o for o in itertools.permutations(range(len(x['bobinas']))) if A.inversion(x['bobinas'], o) <= max(A.inversion(x['bobinas'], tuple(range(len(x['bobinas'])))), 0.05) + 1e-9] for c, x in dic.items()}
    T = {k: {c: np.array([max(M[c][o[q], q] for q in range(len(o))) for o in P[c]]) for c in M} for k, M in todas.items()}
    base_mejor = {c: P[c][int(T[CASOS[0]][c].argmin())] for c in P}
    filas = []
    for caso in CASOS:
        M = todas[caso]
        for n in (4, 5):
            ids = [c for c in M if M[c].shape[0] == n]
            X = np.stack([M[c] for c in ids]).reshape(-1, n)
            act = np.array([T[caso][c][P[c].index(tuple(range(n)))] for c in ids]); mej = np.array([T[caso][c].min() for c in ids])
            # regla: lámina más delgada a la posición 2, con el menor número de movimientos permitido
            hr = []; hb = []; share = []
            for c, a in zip(ids, act):
                b = dic[c]['bobinas']; i = int(np.argmin([x[1] for x in b]))
                cand = [(sum(o[q] != q for q in range(n)), A.inversion(b, o), k) for k, o in enumerate(P[c]) if o[1] == i]
                hr.append(T[caso][c][min(cand)[2]] if cand else a); hb.append(T[caso][c][P[c].index(base_mejor[c])])
                if a - T[caso][c].min() >= .25:
                    thin = {j for j, x in enumerate(b) if x[1] <= min(z[1] for z in b) + 1e-9}
                    casi = [o for o, v in zip(P[c], T[caso][c]) if v <= T[caso][c].min() + .05]
                    share.append(np.mean([o[1] in thin for o in casi]))
            hr = np.array(hr); hb = np.array(hb); g = act - mej
            filas.append(dict(caso=caso, n=n, mejor_posicion=int(np.bincount(X.argmin(1), minlength=n).argmax()) + 1, peor_posicion=int(np.bincount(X.argmax(1), minlength=n).argmax()) + 1,
                              gana_optimo_h=g.mean(), orden_base_h=(act - hb).mean(), orden_base_empeora_pct=100 * np.mean(act - hb < -.1),
                              regla_h=(act - hr).mean(), regla_pct_optimo=100 * (act - hr).sum() / g.sum(), regla_empeora_pct=100 * np.mean(act - hr < -.1),
                              delgada_en_p2_pct=100 * np.mean(share), cargas_con_ganancia=len(share)))
    t = pd.DataFrame(filas); t.to_csv(f'{HERE}/resultados/orden_repartos.csv', index=False); print(t.round(3).to_string(index=False))
