"""Cuánto cambia, según el modelo, el tiempo de saturación requerido al cambiar el ORDEN de las mismas bobinas."""
import os, sys, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
S = None
ESC = {'base': {}, 'h -30 %': {'esc_h': 0.7}, 'h +30 %': {'esc_h': 1.3}, 'contacto de fuentes': {'contacto': 'fuentes'}, 'rampa 2x lenta': {'estira': 2.0}}

def _ini():
    global S
    import sim_cargas
    S = sim_cargas

def evalua(arg):
    c, orden, esc = arg
    bob = [c['bobinas'][i] for i in orden]
    o = S.simular_carga(bob, 8.0, c['T_gas'], S.G['ACERO_1006'], extra_h=40.0, T_obj=600.0, parar_al_llegar=True, **ESC[esc])
    return c['carga'], orden, esc, o.get('horas_requeridas', np.nan)

def diam(b):   # diámetro exterior aproximado (m)
    return 2 * np.sqrt(b[2] / (7870 * b[0] / 1000) / np.pi + 0.254 ** 2)

def inversion(bob, orden):
    return float(sum(max(diam(bob[orden[i + 1]]) - diam(bob[orden[i]]), 0) for i in range(len(orden) - 1)))

if __name__ == '__main__':
    salida = sys.argv[1]; _ini()
    cargas = S.cargas_cs(); rng = np.random.default_rng(1)
    c4 = [c for c in cargas if len(c['bobinas']) == 4]; c5 = [c for c in cargas if len(c['bobinas']) == 5]
    muestra = [c4[i] for i in rng.choice(len(c4), 45, replace=False)] + [c5[i] for i in rng.choice(len(c5), 15, replace=False)]
    with Pool(8, initializer=_ini) as p:
        tareas = [(c, o, 'base') for c in muestra for o in itertools.permutations(range(len(c['bobinas'])))]
        r = pd.DataFrame(p.map(evalua, tareas, chunksize=4), columns=['carga', 'orden', 'esc', 'horas'])
        filas = []; elegidos = []
        for c in muestra:
            x = r[r.carga == c['carga']].copy(); n = len(c['bobinas']); actual = tuple(range(n))
            x['inv'] = [inversion(c['bobinas'], o) for o in x.orden]
            h0 = x[x.orden == actual].horas.iat[0]
            regla = x[x.inv <= max(inversion(c['bobinas'], actual), 0.05) + 1e-9]
            libre = x.loc[x.horas.idxmin()]; mejor = regla.loc[regla.horas.idxmin()]
            filas.append(dict(carga=c['carga'], n=n, actual=h0, mejor_con_regla=mejor.horas, mejor_libre=libre.horas, peor=x.horas.max(),
                              azar=x.horas.mean(), cambia_regla=mejor.horas < h0 - 0.05))
            for tipo, fila in (('con regla', mejor), ('libre', libre)):
                elegidos.append((c, actual, fila.orden, tipo))
        f = pd.DataFrame(filas); f.to_csv(os.path.join(salida, 'acomodo_posiciones.csv'), index=False)
        print(f'cargas probadas: {len(f)} | sin dato: {int(f[["actual"]].isna().sum().iat[0])} | ordenamientos simulados: {len(r)}')
        print('horas de saturación requeridas (punto frío a 600 °C), media:', f[['actual', 'azar', 'peor', 'mejor_con_regla', 'mejor_libre']].mean().round(2).to_dict())
        for col, nom in (('mejor_con_regla', 'respetando "mayor diámetro abajo"'), ('mejor_libre', 'cualquier orden')):
            g = f.actual - f[col]
            print(f'  ganancia {nom}: media {g.mean():.2f} h | mediana {g.median():.2f} h | cargas que ganan >0.25 h: {100 * (g > 0.25).mean():.0f} % | >1 h: {100 * (g > 1).mean():.0f} %')
        # ¿el orden elegido sigue ganando con otros supuestos?
        t2 = []
        for esc in list(ESC)[1:]:
            for c, actual, o, tipo in elegidos:
                t2 += [(c, actual, esc), (c, o, esc)]
        r2 = pd.DataFrame(p.map(evalua, t2, chunksize=2), columns=['carga', 'orden', 'esc', 'horas']).drop_duplicates(['carga', 'orden', 'esc'])
        tabla = {(a, b, e): h for a, b, e, h in r2.itertuples(index=False)}
        res = []
        for esc in list(ESC)[1:]:
            for tipo in ('con regla', 'libre'):
                g = np.array([tabla[(c['carga'], a, esc)] - tabla[(c['carga'], o, esc)] for c, a, o, t in elegidos if t == tipo])
                res.append(dict(escenario=esc, tipo=tipo, ganancia_media_h=np.nanmean(g), empeoran_pct=100 * np.mean(g < -0.1)))
        res = pd.DataFrame(res); res.to_csv(os.path.join(salida, 'acomodo_robustez.csv'), index=False)
        print('\nmismo orden elegido en el caso base, evaluado con otros supuestos:'); print(res.round(2).to_string(index=False))
