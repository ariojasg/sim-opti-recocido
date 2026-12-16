"""Tiempo requerido de CADA bobina en CADA posición (600 °C). En el modelo las bobinas no intercambian calor entre sí y ven el
mismo gas, así que el tiempo de un orden es el máximo de los tiempos de sus parejas bobina-posición.
Uso: DATOS=<carpeta .pkl> python matriz_posiciones.py"""
import os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
from numba import njit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_cargas as S
G = S.G; _paso = S._paso
UMBRAL = 600.0

@njit
def _hasta(tr, Tr, Tg, t_meseta, H, dt, lam, ev, lg, r, dr, kf, Az, al, gr, gz, nr, nz):
    T = np.full((nr, nz), 25.0); Tn = T.copy(); lr = np.empty((nr, nz)); lz = lr.copy(); Q = lr.copy(); t = 0.0
    while t < t_meseta + 60 * 3600.0:
        g = np.interp(t, tr, Tr) if t <= t_meseta else Tg
        _paso(T, Tn, g, H, dt, lam, ev, lg, r, dr, kf, Az, al, gr, gz, lr, lz, Q)
        T[:] = Tn; t += dt
        if T.min() >= UMBRAL:
            return (t - t_meseta) / 3600.0
    return np.nan

def matriz(c, nr=21, nz=21):
    bob = c['bobinas']; n = len(bob); H = S.h_por_bobina(n); mat = G['ACERO_1006']
    ev = G['_entalpia_volumetrica'](mat); lam = np.array(mat['lambda'], float); lg = np.asarray(G['_lam_tab'], float)
    eps, tan, bb = S.parametros_contacto(None); tr, Tr = S.rampa(c['T_gas']); M = np.empty((n, n)); rc = np.min(np.diff(ev))
    for i, (a, e, w) in enumerate(bob):
        r, dr, Az, al, gr, gz, _ = S.geometria(a, w, nr, nz)
        kf = np.array([e / 1000.0, bb, eps, G['psi'], G['sigma'], G['sigma_p'], tan])
        for p in range(n):
            Gm = np.zeros((nr, nz)); Gm[:-1] += 40.0 * gr; Gm[1:] += 40.0 * gr; Gm[:, :-1] += lam.max() * gz; Gm[:, 1:] += lam.max() * gz
            Gm[0] += H[p, 0] * 2 * np.pi * r[0] * al; Gm[-1] += H[p, 1] * 2 * np.pi * r[-1] * al; Gm[:, 0] += H[p, 2] * Az; Gm[:, -1] += H[p, 3] * Az
            dt = min(10.0, 0.9 * float(np.min(rc * np.outer(Az, al) / Gm)))
            M[i, p] = _hasta(tr.astype(float), Tr.astype(float), float(c['T_gas']), float(tr[-1]), H[p], dt, lam, ev, lg, r, dr, kf, Az, al, gr, gz, nr, nz)
    return c['carga'], M

if __name__ == '__main__':
    cargas = S.cargas_cs()
    with Pool(8) as p:
        M = dict(p.map(matriz, cargas, chunksize=4))
    pd.to_pickle(M, os.path.join(os.environ['DATOS'], 'matriz_pos.pkl'))
    # comprobación contra las simulaciones completas de cada orden permitido
    x = pd.read_pickle(os.path.join(os.environ['DATOS'], 'horas_B.pkl')); k = int(np.where(x['umbrales'] == UMBRAL)[0][0])
    d = np.array([max(M[c][o[pos], pos] for pos in range(len(o))) - x['horas'][j, k] for j, (c, o) in enumerate(zip(x['filas'].carga, x['filas'].orden))])
    print('cargas', len(M), '| simulaciones bobina-posicion', sum(m.size for m in M.values()))
    print('matriz contra simulacion completa: ordenes', len(d), '| dif media abs %.5f h | p99 %.5f | max %.5f' % (np.abs(d).mean(), np.quantile(np.abs(d), .99), np.abs(d).max()))
    print('posiciones h [r_in, r_out, inferior, superior]'); 
    for n in (4, 5): print(n, np.round(S.h_por_bobina(n), 1).tolist())
