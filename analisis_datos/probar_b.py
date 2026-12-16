"""Compara contra los termopares de Yang et al. las dos expresiones de b, con las demás constantes fijas (y las otras combinaciones)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'validar_articulo.py'), encoding='utf-8').read()
V = {'__file__': os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'validar_articulo.py')), '__name__': 'v'}
exec(compile(src[:src.index("R = os.path.join(os.path.dirname")], 'validar', 'exec'), V)
S = V['S']; G = S.G
P = G['P_mpa']
B = {'b adoptada (24.7; 0.005)': 24.7e-6 * np.exp(-5e-3 * P), 'b de Yang (42.7; 0.05)': 42.7e-6 * np.exp(-5e-2 * P)}
TAN = {'0.200': 0.125 * (G['sigma_p'] * 1e6) ** 0.402, '0.08554': 0.08554}
original = S.parametros_contacto
filas = []
for acero in ('1006', '1010'):
    for eps in (0.08554, 0.8):
        for ntan, tan in TAN.items():
            for nb, bb in B.items():
                S.parametros_contacto = lambda c=None, e=eps, t=tan, b_=bb: (e, t, b_)
                h = V['correr'](acero, None)
                T = np.array([h.centro1.max(), h.centro2.max(), np.interp(17.30, h.t_h, h.max3), np.interp(17.28, h.t_h, h.max4)])
                horas = np.array([h.t_h[h.centro1.idxmax()], h.t_h[h.centro2.idxmax()]])
                e = T - np.array([667.2, 671.2, 707.3, 711.6])
                filas.append(dict(acero=acero, emisividad=eps, tan=ntan, b=nb, T1=T[0], T2=T[1], T3=T[2], T4=T[3], err_medio_abs=np.abs(e).mean(), err_min=np.abs(e).min(), err_max=np.abs(e).max(),
                                  h1=horas[0], h2=horas[1], err_hora_max=np.abs(horas - 18.5).max()))
t = pd.DataFrame(filas); t.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reporte', 'prueba_b.csv'), index=False)
print('b a 8 MPa (um):', {k: round(v * 1e6, 2) for k, v in B.items()})
print(t.round(2).to_string(index=False))
