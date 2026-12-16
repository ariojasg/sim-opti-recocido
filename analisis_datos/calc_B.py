"""Horas de saturación requeridas por TODAS las cargas CS en cada orden permitido, para umbrales de 555 a 615 °C."""
import os, sys, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probar_acomodo as A
UMBRALES = np.arange(float(os.environ.get('U_MIN', 555.0)), float(os.environ.get('U_MAX', 615.0)) + 0.5, 1.0)
S = None

def _ini():
    global S
    import sim_cargas
    S = sim_cargas

def evalua(arg):
    c, orden = arg
    o = S.simular_carga([c['bobinas'][i] for i in orden], 8.0, c['T_gas'], S.G['ACERO_1006'], extra_h=52.0, umbrales=UMBRALES)
    return o['horas'].astype(np.float32)

if __name__ == '__main__':
    _ini(); cargas = S.cargas_cs()
    # solo órdenes que no ponen más diámetro arriba que el orden actual (tolerancia 0.05 m); incluye el actual
    tareas = [(c, o) for c in cargas for o in itertools.permutations(range(len(c['bobinas'])))
              if A.inversion(c['bobinas'], o) <= max(A.inversion(c['bobinas'], tuple(range(len(c['bobinas'])))), 0.05) + 1e-9]
    print('cargas', len(cargas), '| simulaciones', len(tareas), flush=True)
    with Pool(8, initializer=_ini) as p:
        horas = p.map(evalua, tareas, chunksize=16)
    filas = pd.DataFrame(dict(carga=[c['carga'] for c, _ in tareas], orden=[o for _, o in tareas],
                              inv=[A.inversion(c['bobinas'], o) for c, o in tareas]))
    pd.to_pickle(dict(umbrales=UMBRALES, filas=filas, horas=np.vstack(horas)), os.path.join(os.environ['DATOS'], os.environ.get('SALIDA_B', 'horas_B.pkl')))
    print('listo', flush=True)
