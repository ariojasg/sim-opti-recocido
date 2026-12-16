"""Simula cada carga con la geometría de sus bobinas y la saturación registrada por Ternium.
Usa las ecuaciones de recocido_bobina.py (versión compilada). Requiere u.pkl y cargas.pkl (ver carga.py y cargas.py).
Variables de entorno: DATOS (carpeta de los .pkl)."""
import os, sys, numpy as np, pandas as pd
from textwrap import dedent
PROY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS = os.environ.get('DATOS', os.path.join(PROY, 'analisis_datos'))
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('RUTA_TG', os.path.join(PROY, 'Tg_fig10_corregido.csv'))
from numba import njit

def _cargar_modelo():
    src = open(os.path.join(PROY, 'recocido_bobina.py'), encoding='utf-8').read()
    base = src[:src.index('print("Ejecutando simulación controlada')]
    g = {}; so = sys.stdout; sys.stdout = open(os.devnull, 'w'); exec(compile(base, 'modelo', 'exec'), g); sys.stdout = so
    full = src[:src.index('    # ---- Datos fijos del evaluador ----')]
    g['njit'] = njit; exec(dedent(full[full.index('    @njit(cache=False)'):]), g)
    return g
G = _cargar_modelo()
_paso = G['_paso_nb']

T_SAT_DEFECTO_F = 1241.0          # mediana de las cargas con temperatura registrada
T_SAT_VALIDA_F = (1200.0, 1300.0) # fuera de este rango se trata como faltante
QS = np.array([259e3, 336e3, 522e3])
# curva de calentamiento y enfriamiento supuesta (CSV original completo, sin recortar)
_csv = pd.read_csv(os.environ['RUTA_TG']); TC_S = _csv.iloc[:, 0].values * 3600.0; TG_C = _csv.iloc[:, 1].values.astype(float)
I_MAX = int(np.argmax(TG_C))

def h_por_bobina(n, esc=1.0):
    """Reparto de caudal del artículo generalizado a n bobinas (para n=4 reproduce H_BOBINAS)."""
    zeta = G['ZETA']; ult = 1.0 / (2 + n)
    fd = [ult * zeta ** (n - 2 - i) for i in range(n - 1)]
    queda = 1.0; placas = []; lateral = []
    for f in fd:
        lateral.append(queda); placas.append(queda * f); queda *= (1 - f)
    lateral.append(queda); sup = placas + [queda]
    H = np.zeros((n, 4)); ex = G['EXP_H']
    for i in range(n):
        H[i, 0] = G['h_r_in_base'] * lateral[i] ** ex; H[i, 1] = G['h_r_out_base'] * lateral[i] ** ex
        H[i, 3] = G['h_z_top_base'] * (sup[i] / placas[0]) ** ex
        H[i, 2] = 0.0 if i == 0 else G['h_z_bot_base'] * (placas[i - 1] / placas[0]) ** ex
    return H * esc

def parametros_contacto(contacto=None):
    """(emisividad, pendiente de rugosidad, separación b en m). None = los del modelo principal."""
    if contacto is None:
        return G['epsilon'], G['TAN_THETA'], G['b']
    if contacto == 'anterior':
        return 0.08554, 0.125 * (G['sigma_p'] * 1e6) ** 0.402, 24.7e-6 * np.exp(-5e-3 * G['P_mpa'])
    if contacto == 'fuentes':
        return 0.8, 0.08554, 42.7e-6 * np.exp(-5e-2 * G['P_mpa'])
    raise ValueError(contacto)

def rampa(T_meseta, estira=1.0):
    """Rampa del CSV hasta T_meseta (con el punto de cruce). `estira` > 1 la hace más lenta."""
    i = int(np.argmax(TG_C >= T_meseta))
    t_c = np.interp(T_meseta, TG_C[i - 1:i + 1], TC_S[i - 1:i + 1])
    return np.append(TC_S[:i], t_c) * estira, np.append(TG_C[:i], T_meseta)

def bajada(T_meseta):
    """Rama de enfriamiento del CSV a partir del primer punto <= T_meseta."""
    i = int(np.where(TG_C >= 0.98 * TG_C[I_MAX])[0].max())
    for j in range(i, len(TC_S)):
        if TG_C[j] <= T_meseta:
            t0 = TC_S[j] if j == i else np.interp(T_meseta, [TG_C[j], TG_C[j - 1]], [TC_S[j], TC_S[j - 1]])
            return TC_S[TC_S > t0] - t0, np.minimum(TG_C[TC_S > t0], T_meseta), 
    raise ValueError('sin rama de bajada')

def geometria(ancho_mm, peso_kg, nr, nz):
    r_i = G['D_INTERIOR'] / 2.0
    r_o = np.sqrt(peso_kg / (7870.0 * ancho_mm / 1000.0) / np.pi + r_i ** 2)
    alto = ancho_mm / 1000.0
    r = np.linspace(r_i, r_o, nr); dr = r[1] - r[0]; dz = alto / (nz - 1)
    rc = np.concatenate([[r[0]], 0.5 * (r[1:] + r[:-1]), [r[-1]]]); Az = np.pi * (rc[1:] ** 2 - rc[:-1] ** 2)
    al = np.full(nz, dz); al[0] = al[-1] = dz / 2
    gr = 2 * np.pi * rc[1:-1][:, None] * al[None, :] / dr
    gz = np.repeat(Az[:, None], nz - 1, axis=1) / dz
    return r, dr, Az, al, gr, gz, r_o

@njit
def _acumula(T, pico, Z, t_635, dt, t_rel, Qs):
    """Actualiza picos, horas equivalentes (ref. 600 y 650 °C) y tiempo sobre 635 °C de UNA bobina."""
    frio = 1e9; caliente = -1e9
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            v = T[i, j]
            frio = min(frio, v); caliente = max(caliente, v)
            if v > pico[i, j]: pico[i, j] = v
            if v >= 635.0: t_635[i, j] += dt
            if v > 450.0:
                inv = 1.0 / (v + 273.15)
                for q in range(3):
                    Z[0, q, i, j] += dt / 3600.0 * np.exp(-Qs[q] / 8.314 * (inv - 1.0 / 873.15))
                    Z[1, q, i, j] += dt / 3600.0 * np.exp(-Qs[q] / 8.314 * (inv - 1.0 / 923.15))
    return frio, caliente

def simular_carga(bobinas, t_sat_h, T_gas_sat, mat, nr=21, nz=21, esc_h=1.0, estira=1.0, contacto=None, dt_max=10.0, extra_h=0.0, T_obj=635.0, parar_al_llegar=False, umbrales=None):
    """bobinas: lista de (ancho_mm, espesor_mm, peso_kg) de abajo hacia arriba."""
    n = len(bobinas); H = h_por_bobina(n, esc_h)
    ev = G['_entalpia_volumetrica'](mat); lam = np.array(mat['lambda'], float); lg = np.asarray(G['_lam_tab'], float)
    eps, tan, bb = parametros_contacto(contacto)
    geo = [geometria(a, w, nr, nz) for a, _, w in bobinas]
    kf = [np.array([e / 1000.0, bb, eps, G['psi'], G['sigma'], G['sigma_p'], tan]) for _, e, _ in bobinas]
    # paso estable: capacidad / conductancias (lambda_r acotada por lambda axial)
    dt = dt_max
    rc_min = np.min(np.diff(ev) / 1.0)
    for k, (r, dr, Az, al, gr, gz, _) in enumerate(geo):
        lr_cota = 40.0
        Gm = np.zeros((nr, nz)); Gm[:-1] += lr_cota * gr; Gm[1:] += lr_cota * gr; Gm[:, :-1] += lam.max() * gz; Gm[:, 1:] += lam.max() * gz
        Gm[0] += H[k, 0] * 2 * np.pi * r[0] * al; Gm[-1] += H[k, 1] * 2 * np.pi * r[-1] * al; Gm[:, 0] += H[k, 2] * Az; Gm[:, -1] += H[k, 3] * Az
        dt = min(dt, 0.9 * float(np.min(rc_min * np.outer(Az, al) / Gm)))
    t_r, T_r = rampa(T_gas_sat, estira); t_meseta = t_r[-1]
    t_fin_sat = t_meseta + (t_sat_h + extra_h) * 3600.0
    t_b, T_b = bajada(T_gas_sat)
    T = [np.full((nr, nz), 25.0) for _ in range(n)]; Tn = [x.copy() for x in T]
    pico = [x.copy() for x in T]; Z = [np.zeros((2, 3, nr, nz)) for _ in range(n)]; t635 = [np.zeros((nr, nz)) for _ in range(n)]
    lr = np.empty((nr, nz)); lz = lr.copy(); Qn = lr.copy()
    frio = np.full(n, 25.0); cal = frio.copy()
    ini = fin = None; llega635 = np.full(n, np.nan)
    t = 0.0
    if umbrales is not None:               # horas desde la meseta en que TODA la carga supera cada umbral
        umbrales = np.asarray(umbrales, float); horas_u = np.full(len(umbrales), np.nan); sig = 0
    while True:
        if t <= t_meseta: Tg = np.interp(t, t_r, T_r)
        elif t <= t_fin_sat: Tg = T_gas_sat
        else:
            tb = t - t_fin_sat
            Tg = np.interp(tb, np.concatenate([[0.0], t_b]), np.concatenate([[T_gas_sat], T_b]))
            if tb >= t_b[-1] or cal.max() < 540.0: break
        if ini is None and t >= t_meseta: ini = (frio.copy(), cal.copy())
        if fin is None and t >= t_fin_sat: fin = (frio.copy(), cal.copy())
        for k in range(n):
            r, dr, Az, al, gr, gz, _ = geo[k]
            _paso(T[k], Tn[k], Tg, H[k], dt, lam, ev, lg, r, dr, kf[k], Az, al, gr, gz, lr, lz, Qn)
            T[k], Tn[k] = Tn[k], T[k]
            frio[k], cal[k] = _acumula(T[k], pico[k], Z[k], t635[k], dt, t - t_meseta, QS)
            if np.isnan(llega635[k]) and frio[k] >= T_obj: llega635[k] = (t - t_meseta) / 3600.0
        if umbrales is not None:
            while sig < len(umbrales) and frio.min() >= umbrales[sig]:
                horas_u[sig] = (t + dt - t_meseta) / 3600.0; sig += 1
            if sig == len(umbrales):
                return dict(horas=horas_u)
            if t > t_fin_sat:              # no alcanzó algún umbral dentro de la saturación máxima simulada
                return dict(horas=horas_u)
        if parar_al_llegar and not np.isnan(llega635).any():
            return dict(horas_requeridas=float(llega635.max()), bobina_limitante=int(np.argmax(llega635)) + 1)
        t += dt
    return dict(t_meseta_h=t_meseta / 3600.0, frio_ini=ini[0], frio_fin=fin[0], cal_fin=fin[1],
                pico_frio=np.array([p.min() for p in pico]), pico_cal=np.array([p.max() for p in pico]),
                llega635_h=llega635, t635_min_h=np.array([x.min() / 3600.0 for x in t635]),
                Z600_min=np.array([z[0].min(axis=(1, 2)).min() for z in Z]), Z650_min=np.array([z[1].min(axis=(1, 2)).min() for z in Z]),
                od=np.array([2 * x[6] for x in geo]), dt=dt)

def cargas_cs():
    u = pd.read_pickle(os.path.join(DATOS, 'u.pkl'))
    salida = []
    for carga, x in u.groupby('carga'):
        x = x.sort_values('pos')
        ts = x.t_sat.iat[0]
        if not ((x.familia == 'CS').all() and 400 <= ts <= 700 and list(x.pos) == list(range(1, len(x) + 1))):
            continue
        if x[['ancho', 'esp', 'peso']].isna().any().any():
            continue
        TF = x.T_sat.iat[0]; medida = T_SAT_VALIDA_F[0] <= TF <= T_SAT_VALIDA_F[1]
        TC = ((TF if medida else T_SAT_DEFECTO_F) - 32.0) / 1.8
        salida.append(dict(carga=carga, t_sat_h=ts / 60.0, T_gas=TC, T_medida=medida, bobinas=list(zip(x.ancho, x.esp, x.peso)), t_neto_h=x.t_neto.iat[0] / 60.0))
    return salida
