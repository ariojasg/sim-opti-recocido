"""Selecciona la mejor curva por carga y escenario (malla 21x21), prueba su robustez y hace la figura."""
import os, sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sa_curva as C
VARIANTES = {'base': {}, 'contacto de las fuentes': dict(contacto='fuentes'), 'convección -30 %': dict(esc_h=0.7), 'convección +30 %': dict(esc_h=1.3), 'malla 31x31': dict(nr=31)}


def evalua(arg):
    c, kappa, x, nombre = arg
    kw = dict(VARIANTES[nombre]); m = kw.pop('nr', 21)
    P = C.preparar(c['bobinas'], m, m, **kw); ref = C.simular(P, C.curva_ref()); lim = C.limites(ref)
    res = C.simular(P, C.curva_desde_x(np.array(x)))
    e = C.excesos(res, lim, kappa); e10 = C.excesos(res, C.limites(ref, 10.0), kappa)
    return dict(carga=c['nombre'], kappa=kappa, variante=nombre, horas_ref=ref['horas'], horas=res['horas'], llego=res['llego'],
                exc_dT=e['dT'], exc_rampa=e['rampa'], exc_caliente=e['caliente'], exc10_dT=e10['dT'], exc10_rampa=e10['rampa'])


def main():
    aj = json.load(open(f'{C.SAL}/ajuste21.json')); cs = {c['nombre']: c for c in C.cargas_elegidas()}
    elegidas = []
    for nombre, c in cs.items():
        for k in C.KAPPAS:
            g = [q for q in aj if q['carga'] == nombre and q['kappa'] == k]
            fact = [q for q in g if q['horas'] is not None]
            ref = g[0]['horas_ref']
            mejor = min(fact, key=lambda q: q['horas']) if fact else None
            usa_ref = k >= 1.0 and (mejor is None or mejor['horas'] >= ref - 0.05)   # la referencia es factible si kappa >= 1
            x = np.append(C.BASE, 1.0).tolist() if usa_ref else (None if mejor is None else mejor['x'])
            elegidas.append(dict(carga=nombre, kappa=k, x=x, usa_ref=usa_ref, horas_ref=ref,
                                 horas=ref if usa_ref else (None if mejor is None else mejor['horas']),
                                 semillas_factibles=len(fact),
                                 horas_semillas=sorted(round(q['horas'], 3) for q in fact)))
    json.dump(elegidas, open(f'{C.SAL}/elegidas.json', 'w'), indent=1, default=float)
    t = pd.DataFrame(elegidas); t['cambio_h'] = t.horas - t.horas_ref; t['cambio_pct'] = 100 * t.cambio_h / t.horas_ref
    print(t[['carga', 'kappa', 'horas_ref', 'horas', 'cambio_h', 'cambio_pct', 'usa_ref', 'semillas_factibles', 'horas_semillas']].round(3).to_string(index=False))
    tareas = [(cs[e['carga']], e['kappa'], e['x'], v) for e in elegidas if e['x'] is not None and not e['usa_ref'] for v in VARIANTES]
    with Pool(8) as p:
        rob = pd.DataFrame(p.map(evalua, tareas, chunksize=1))
    rob['cambio_h'] = rob.horas - rob.horas_ref
    rob.to_csv(f'{C.SAL}/robustez.csv', index=False)
    rob['cumple'] = rob.llego & (rob[['exc_dT', 'exc_rampa', 'exc_caliente']].max(axis=1) <= 1e-9)
    print('\nrobustez (mismas curvas, otros supuestos; límites recalculados con la referencia bajo cada supuesto)')
    print(rob[['carga', 'kappa', 'variante', 'cambio_h', 'cumple', 'exc_dT', 'exc_rampa', 'exc10_dT', 'exc10_rampa']].round(2).to_string(index=False))
    print(rob.groupby('variante').agg(n=('cumple', 'size'), cumplen=('cumple', 'sum'), max_exc_dT=('exc_dT', 'max'), max_exc_rampa=('exc_rampa', 'max')).round(2))
    # ---------- figura ----------
    plt.rcParams.update({'font.size': 11, 'axes.titleweight': 'bold', 'axes.grid': True, 'grid.alpha': .3, 'savefig.dpi': 170, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
    col = {0.9: '#4d4d4d', 1.0: '#1f5f99', 1.1: '#e07b00', 1.25: '#b2182b'}
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    c = cs['típica']; P = C.preparar(c['bobinas'], 21, 21)
    def dibuja(x, **kw):
        curva = C.curva_ref() if x is None else C.curva_desde_x(np.array(x))
        r = C.simular(P, curva); tt = np.linspace(0, r['horas'], 1500)
        axs[0].plot(tt, np.interp(tt * 3600, curva[0], curva[1]), **kw); axs[0].plot(r['horas'], np.interp(r['horas'] * 3600, curva[0], curva[1]), 'o', color=kw['color'])
    dibuja(None, color='black', ls=':', lw=2.4, label='Referencia')
    for e in elegidas:
        if e['carga'] == 'típica' and e['x'] is not None and not e['usa_ref']:
            dibuja(e['x'], color=col[e['kappa']], lw=1.8, label=f"Límite al {round(100 * e['kappa'])} %")
    axs[0].set_xlabel('Tiempo desde el arranque (h)'); axs[0].set_ylabel('Temperatura del gas (°C)'); axs[0].set_title('Curvas de gas, carga típica'); axs[0].legend(loc='lower right', fontsize=10)
    for nombre, mk, cl in (('típica', 'o', '#1f5f99'), ('pesada', 's', '#e07b00'), ('lenta', '^', '#4d4d4d')):
        g = t[(t.carga == nombre) & t.horas.notna()]
        axs[1].plot(100 * g.kappa, g.cambio_h, marker=mk, color=cl, label=f'Carga {nombre}')
    axs[1].axhline(0, color='black', lw=.8); axs[1].set_xticks([90, 100, 110, 125]); axs[1].set_xlabel('Límite respecto a la referencia (%)'); axs[1].set_ylabel('Cambio del tiempo de calentamiento (h)'); axs[1].set_title('Tiempo frente a la referencia'); axs[1].legend()
    fig.savefig(f'{C.SAL}/f_curva.png'); plt.close(fig)
    print('RESUMEN_LISTO')


if __name__ == '__main__':
    main()
