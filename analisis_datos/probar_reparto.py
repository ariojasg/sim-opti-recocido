"""¿El orden elegido sigue ganando si cambia el reparto de gas entre posiciones (el supuesto clave)?"""
import os, sys, ast, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probar_acomodo as A
S = None
CASOS = ['reparto del artículo', 'placas con igual fracción (zeta=1)', 'reparto más desigual (zeta=1.25)', 'tapa superior igual que las demás', 'mismo h en todas las posiciones']

def _ini():
    global S
    import sim_cargas
    S = sim_cargas
    S._h_original = S.h_por_bobina

def evalua(arg):
    c, orden, caso = arg
    z0 = S.G['ZETA']; base = S._h_original
    def h_mod(n, esc=1.0):
        if caso.startswith('placas'): S.G['ZETA'] = 1.0
        elif caso.startswith('reparto más'): S.G['ZETA'] = 1.25
        H = base(n, esc); S.G['ZETA'] = z0
        if caso.startswith('tapa'): H[n - 1, 3] = H[n - 2, 3]
        if caso.startswith('mismo'):
            H[:, 0] = H[:, 0].mean(); H[:, 1] = H[:, 1].mean(); H[:, 3] = H[:, 3].mean(); H[1:, 2] = H[1:, 2].mean()
        return H
    S.h_por_bobina = h_mod
    o = S.simular_carga([c['bobinas'][i] for i in orden], 8.0, c['T_gas'], S.G['ACERO_1006'], extra_h=40.0, T_obj=600.0, parar_al_llegar=True)
    S.h_por_bobina = base
    return c['carga'], orden, caso, o.get('horas_requeridas', np.nan)

if __name__ == '__main__':
    R = sys.argv[1]; _ini()
    f = pd.read_csv(os.path.join(R, 'acomodo_posiciones.csv'))
    cargas = {c['carga']: c for c in S.cargas_cs()}
    muestra = [cargas[k] for k in f.carga]
    with Pool(8, initializer=_ini) as p:
        tareas = [(c, o, caso) for caso in CASOS for c in muestra for o in __import__('itertools').permutations(range(len(c['bobinas'])))]
        r = pd.DataFrame(p.map(evalua, tareas, chunksize=4), columns=['carga', 'orden', 'caso', 'horas'])
    r.to_pickle(os.path.join(os.environ['DATOS'], 'reparto.pkl'))
    elegido = {}; filas = []
    for caso in CASOS:
        gan = {'con regla': [], 'libre': []}; opt = {'con regla': [], 'libre': []}
        for c in muestra:
            n = len(c['bobinas']); actual = tuple(range(n))
            x = r[(r.carga == c['carga']) & (r.caso == caso)].copy(); h = dict(zip(x.orden, x.horas))
            inv = {o: A.inversion(c['bobinas'], o) for o in h}
            ok = [o for o in h if inv[o] <= max(inv[actual], 0.05) + 1e-9]
            for tipo, cand in (('con regla', ok), ('libre', list(h))):
                mejor = min(cand, key=lambda o: h[o])
                if caso == CASOS[0]: elegido[(c['carga'], tipo)] = mejor
                gan[tipo].append(h[actual] - h[elegido[(c['carga'], tipo)]]); opt[tipo].append(h[actual] - h[mejor])
        for tipo in gan:
            g = np.array(gan[tipo])
            filas.append(dict(caso=caso, orden=tipo, gana_orden_elegido_h=g.mean(), empeoran_pct=100 * np.mean(g < -0.1), gana_si_se_reoptimiza_h=np.mean(opt[tipo])))
    t = pd.DataFrame(filas); t.to_csv(os.path.join(R, 'acomodo_reparto.csv'), index=False); print(t.round(2).to_string(index=False))
    # ¿que patron tiene el mejor orden?
    print('\npatrón del mejor orden (reparto del artículo): posición (1 = abajo) donde queda la bobina...')
    for tipo in ('con regla', 'libre'):
        for nom, clave in (('más ancha', lambda b: b[0]), ('de mayor diámetro', A.diam), ('más pesada', lambda b: b[2]), ('de lámina más delgada', lambda b: -b[1])):
            pos = {4: [], 5: []}
            for c in muestra:
                o = elegido[(c['carga'], tipo)]; vals = [clave(c['bobinas'][i]) for i in o]; pos[len(o)].append(int(np.argmax(vals)) + 1)
            print(f'  [{tipo:9s}] {nom:22s} 4 bobinas: ' + str(pd.Series(pos[4]).value_counts(normalize=True).sort_index().mul(100).round().astype(int).to_dict()))
    mas = np.mean([A.inversion(c['bobinas'], elegido[(c['carga'], 'libre')]) > A.inversion(c['bobinas'], tuple(range(len(c['bobinas'])))) + 0.05 for c in muestra])
    print(f'  el orden libre pone más diámetro arriba que el actual en {100 * mas:.0f} % de las cargas')
