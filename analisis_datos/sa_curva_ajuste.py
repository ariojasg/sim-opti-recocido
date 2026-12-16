"""Reajusta en malla 21x21 la mejor curva de cada carga y escenario hallada en 15x15 (sa_curva.py)."""
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sa_curva as C
ITER2 = int(os.environ.get('ITER2', 800))

def tarea(arg):
    c, kappa, semilla, x0 = arg
    P = C.preparar(c['bobinas'], 21, 21); ref = C.simular(P, C.curva_ref()); lim = C.limites(ref)
    rng = np.random.default_rng(100 + semilla)
    x = np.array(x0); J, f = C.puntaje(C.simular(P, C.curva_desde_x(x)), lim, kappa, ref['horas'])
    mejor = (C.simular(P, C.curva_desde_x(x))['horas'], x.copy()) if f else None
    for it in range(ITER2):
        frac = it / (ITER2 - 1); tau = 0.02 * (0.0003 / 0.02) ** frac; amp = 0.03 * (0.003 / 0.03) ** frac
        y = C.proponer(x, amp, rng); r = C.simular(P, C.curva_desde_x(y)); Jy, fy = C.puntaje(r, lim, kappa, ref['horas'])
        if fy and (mejor is None or r['horas'] < mejor[0]):
            mejor = (r['horas'], y.copy())
        if Jy <= J or rng.random() < np.exp(-(Jy - J) / tau):
            x, J = y, Jy
    return dict(carga=c['nombre'], kappa=kappa, semilla=semilla, horas_ref=ref['horas'],
                horas=None if mejor is None else mejor[0], x=None if mejor is None else mejor[1].tolist())

if __name__ == '__main__':
    corr = json.load(open(f'{C.SAL}/corridas.json')); cs = C.cargas_elegidas(); tareas = []
    for c in cs:
        for k in C.KAPPAS:
            g = sorted([q for q in corr if q['carga'] == c['nombre'] and q['kappa'] == k and q['x']], key=lambda q: q['horas'])
            for j in range(3):           # parte de las tres soluciones (una por semilla de la búsqueda)
                tareas.append((c, k, j, g[j % len(g)]['x']))
    with Pool(8) as p:
        out = []
        for r in p.imap_unordered(tarea, tareas):
            out.append(r); json.dump(out, open(f'{C.SAL}/ajuste21.json', 'w'), default=float)
            print(len(out), '/', len(tareas), r['carga'], r['kappa'], r['semilla'], None if r['horas'] is None else round(r['horas'], 3), flush=True)
    print('AJUSTE_LISTO')
