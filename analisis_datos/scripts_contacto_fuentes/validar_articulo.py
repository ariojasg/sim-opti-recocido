"""Compara nuestro modelo con las cuatro bobinas SPCC y los termopares enterrados de Yang et al. (2025)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['RUTA_TG'] = '/Users/andresriojasgarza/Downloads/Tg_fig10.csv'
import sim_cargas as S
G = S.G
# Tabla 3 del artículo: diámetro exterior, ancho, espesor (mm), largo (m), peso (kg); bobina 1 = abajo
BOB = [(1869, 1272, 1.50, 1634, 24490), (1867, 1250, 1.50, 1629, 23993), (1837, 1272, 1.48, 1593, 23557), (1761, 1272, 1.50, 1428, 21417)]
DI = [np.sqrt((od / 1000) ** 2 - w / (7860 * an / 1000) * 4 / np.pi) for od, an, _, _, w in BOB]
print('diámetro interior inferido de peso, ancho y diámetro exterior (m):', np.round(DI, 3))
DINT = 0.610
csv = pd.read_csv(os.environ['RUTA_TG']); tc = csv.iloc[:, 0].values * 3600; Tg = csv.iloc[:, 1].values.astype(float)

def correr(acero, contacto, nr=31, nz=31, dt_max=10.0):
    mat = G['ACERO_' + acero]; H = S.h_por_bobina(4)
    if contacto == 'fuentes': eps, tan, bb = G['epsilon'], G['TAN_THETA'], G['b']
    else: eps, tan, bb = 0.08554, 0.125 * (G['sigma_p'] * 1e6) ** 0.402, 24.7e-6 * np.exp(-5e-3 * G['P_mpa'])
    ev = G['_entalpia_volumetrica'](mat); lam = np.array(mat['lambda'], float); lg = np.asarray(G['_lam_tab'], float)
    geo = []
    for od, an, e, _, _ in BOB:
        ri, ro, alto = DINT / 2, od / 2000, an / 1000
        r = np.linspace(ri, ro, nr); dr = r[1] - r[0]; dz = alto / (nz - 1)
        rc = np.concatenate([[r[0]], 0.5 * (r[1:] + r[:-1]), [r[-1]]]); Az = np.pi * (rc[1:] ** 2 - rc[:-1] ** 2)
        al = np.full(nz, dz); al[0] = al[-1] = dz / 2
        gr = 2 * np.pi * rc[1:-1][:, None] * al[None, :] / dr; gz = np.repeat(Az[:, None], nz - 1, axis=1) / dz
        kf = np.array([e / 1000, bb, eps, G['psi'], G['sigma'], G['sigma_p'], tan])
        geo.append((r, dr, Az, al, gr, gz, kf))
    T = [np.full((nr, nz), 25.0) for _ in range(4)]; Tn = [x.copy() for x in T]; lr = np.empty((nr, nz)); lz = lr.copy(); Q = lr.copy()
    dt = min(dt_max, 8.0 if nr > 31 else dt_max); t = 0.0; hist = []; prox = 0.0
    while t <= tc[-1]:
        g = np.interp(t, tc, Tg)
        if t >= prox:
            hist.append([t / 3600, g] + [T[k][nr // 2, nz // 2] for k in range(4)] + [T[k].max() for k in range(4)] + [T[k].min() for k in range(4)]); prox += 60.0
        for k in range(4):
            r, dr, Az, al, gr, gz, kf = geo[k]
            S._paso(T[k], Tn[k], g, H[k], dt, lam, ev, lg, r, dr, kf, Az, al, gr, gz, lr, lz, Q); T[k], Tn[k] = Tn[k], T[k]
        t += dt
    cols = ['t_h', 'gas'] + [f'centro{k}' for k in (1, 2, 3, 4)] + [f'max{k}' for k in (1, 2, 3, 4)] + [f'min{k}' for k in (1, 2, 3, 4)]
    return pd.DataFrame(hist, columns=cols)

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reporte')
MED = [('Punto frío máx., bobina 1 (°C)', 667.2, 666.8, 'pico', 1), ('Hora del máximo, bobina 1 (h)', 18.5, 18.3, 'hora', 1),
       ('Punto frío máx., bobina 2 (°C)', 671.2, 673.5, 'pico', 2), ('Hora del máximo, bobina 2 (h)', 18.5, 18.2, 'hora', 2),
       ('Punto caliente a 17.30 h, bobina 3 (°C)', 707.3, 702.9, 'cal', 3), ('Punto caliente a 17.28 h, bobina 4 (°C)', 711.6, 706.9, 'cal', 4)]
tabla = {'Magnitud': [m[0] for m in MED], 'Termopar': [m[1] for m in MED], 'Modelo del artículo': [m[2] for m in MED]}
for acero in ('1006', '1010'):
    for contacto in ('fuentes', 'anterior'):
        h = correr(acero, contacto); h.to_csv(f'{R}/validacion_{acero}_{contacto}.csv', index=False)
        v = []
        for _, _, _, tipo, k in MED:
            if tipo == 'pico': v.append(h[f'centro{k}'].max())
            elif tipo == 'hora': v.append(h.t_h[h[f'centro{k}'].idxmax()])
            else: v.append(np.interp(17.30 if k == 3 else 17.28, h.t_h, h[f'max{k}']))
        tabla[f'{acero}-{contacto}'] = np.round(v, 2)
t = pd.DataFrame(tabla); t.to_csv(f'{R}/validacion_articulo.csv', index=False)
print(t.to_string(index=False))
temp = [0, 2, 4, 5]
for col in t.columns[2:]:
    e = t[col].values[temp] - t.Termopar.values[temp]; eh = t[col].values[[1, 3]] - t.Termopar.values[[1, 3]]
    print(f'{col:22s} error de temperatura: medio {e.mean():+.1f} °C, absoluto medio {np.abs(e).mean():.1f}, máx {np.abs(e).max():.1f} | error de hora: {eh.round(2)} h')
f = correr('1006', 'fuentes', nr=47, nz=47)
print('malla 47x47: picos centro bobinas 1-2 =', round(f.centro1.max(), 1), round(f.centro2.max(), 1), '| hora', round(f.t_h[f.centro1.idxmax()], 2), round(f.t_h[f.centro2.idxmax()], 2))
