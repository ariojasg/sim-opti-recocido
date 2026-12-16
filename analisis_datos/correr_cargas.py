"""Corre todas las cargas CS (1006 y 1010) y las sensibilidades en una muestra. Uso: python correr_cargas.py SALIDA"""
import os, sys, numpy as np, pandas as pd, copy
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
S = None

def _ini():
    global S
    import sim_cargas
    S = sim_cargas

def material(nombre, cp=1.0, lam=1.0):
    m = copy.deepcopy(S.G['ACERO_1006' if nombre == '1006' else 'ACERO_1010'])
    m['cp'] = [v * cp for v in m['cp']]; m['lambda'] = [v * lam for v in m['lambda']]
    return m

def tarea(arg):
    c, esc, acero, kw = arg
    kw = dict(kw); mat = material(acero, kw.pop('cp', 1.0), kw.pop('lam', 1.0)); dT = kw.pop('dT', 0.0)
    o = S.simular_carga(c['bobinas'], c['t_sat_h'], c['T_gas'] + dT, mat, **kw)
    n = len(c['bobinas']); lim = int(np.argmin(o['frio_fin']))
    resumen = dict(carga=c['carga'], escenario=esc, acero=acero, n=n, t_sat_h=c['t_sat_h'], T_gas=c['T_gas'], T_medida=c['T_medida'], t_neto_h=c['t_neto_h'],
                   t_meseta_h=o['t_meseta_h'], frio_ini=o['frio_ini'].min(), frio_fin=o['frio_fin'].min(), cal_fin=o['cal_fin'].max(), bobina_fria=lim + 1,
                   pico_frio=o['pico_frio'].min(), Z600_min=o['Z600_min'].min(), Z650_min=o['Z650_min'].min(), t635_min_h=o['t635_min_h'].min())
    bobinas = [dict(carga=c['carga'], acero_sim=acero, pos=i + 1, frio_fin=o['frio_fin'][i], pico_frio=o['pico_frio'][i], Z600_min=o['Z600_min'][i],
                    Z650_min=o['Z650_min'][i]) for i in range(n)]
    return resumen, bobinas

if __name__ == '__main__':
    salida = sys.argv[1]; os.makedirs(salida, exist_ok=True)
    _ini()
    cargas = S.cargas_cs()
    with Pool(8, initializer=_ini) as p:
        res = p.map(tarea, [(c, 'base', a, {}) for c in cargas for a in ('1006', '1010')], chunksize=4)
        pd.DataFrame([r for r, _ in res]).to_csv(os.path.join(salida, 'cargas_base.csv'), index=False)
        pd.DataFrame([b for _, bs in res for b in bs]).to_csv(os.path.join(salida, 'bobinas_base.csv'), index=False)
        print('base lista', len(res), flush=True)
        rng = np.random.default_rng(0)
        muestra = [cargas[i] for i in sorted(rng.choice(len(cargas), 80, replace=False))]
        esc = {'base': {}, 'cp -5 %': {'cp': 0.95}, 'cp +5 %': {'cp': 1.05}, 'lambda axial -10 %': {'lam': 0.9}, 'lambda axial +10 %': {'lam': 1.1},
               'h -30 %': {'esc_h': 0.7}, 'h +30 %': {'esc_h': 1.3}, 'contacto de fuentes': {'contacto': 'fuentes'},
               'rampa 1.5 veces más lenta': {'estira': 1.5}, 'rampa 2 veces más lenta': {'estira': 2.0}, 'gas -5 °C': {'dT': -5.0}, 'gas +5 °C': {'dT': 5.0}}
        res = p.map(tarea, [(c, e, '1006', kw) for e, kw in esc.items() for c in muestra] + [(c, 'acero 1010', '1010', {}) for c in muestra], chunksize=2)
        pd.DataFrame([r for r, _ in res]).to_csv(os.path.join(salida, 'sensibilidad.csv'), index=False)
        print('sensibilidad lista', len(res))
