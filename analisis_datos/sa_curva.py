"""Exploración de la curva del gas con recocido simulado, por ESCENARIOS de holgura sobre un ciclo de referencia.

Los límites NO son metalúrgicos: son la envolvente del ciclo de referencia (la rampa del CSV del artículo hasta
685 °C, simulada con la misma carga) multiplicada por kappa:
  - diferencia de temperatura dentro de cada bobina, según la temperatura de su punto frío;
  - rapidez de calentamiento del punto caliente, según su temperatura;
y además la temperatura máxima de cada bobina no puede superar la de la referencia (sin kappa).
Objetivo: horas desde el arranque hasta que todos los nodos llegan a 635 °C, más 1 h fija. Solo se evalúa el
calentamiento (no el enfriamiento). Gas <= 685 °C y sin bajar durante la rampa.

Uso: DATOS=<carpeta .pkl> python sa_curva.py [correr|robustez]
"""
import os, sys, json, numpy as np, pandas as pd
from multiprocessing import Pool
from numba import njit
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SAL = os.path.join(HERE, 'resultados_curva')
import sim_cargas as S
G = S.G; _paso = S._paso

T_GAS_MAX = 685.0; T_UMBRAL = 635.0; PERMANENCIA_H = 1.0
NODOS_H = np.array([0.61, 0.97, 1.51, 2.89, 3.77, 5.63, 6.75, 7.87, 8.55, 9.60])   # horas de la referencia; se estiran con s
NV = len(NODOS_H)
MUESTRA_S = 600.0                                     # cada cuánto se revisan las restricciones
T_MAX_SIM_H = 60.0
ANCHO_BIN = 25.0
TOL = dict(dT=1.0, rampa=2.0, caliente=1.0)           # °C, °C/h, °C
ESCALA = dict(dT=5.0, rampa=5.0, caliente=2.0)
KAPPAS = (0.90, 1.00, 1.10, 1.25)
SEMILLAS = (1, 2, 3)
ITER = int(os.environ.get('ITER', 4000))

_t_ref, _T_ref = S.rampa(T_GAS_MAX)                   # (s, °C) rampa del CSV hasta 685 °C
H_REF_MESETA = _t_ref[-1] / 3600.0
T0_GAS = float(_T_ref[0])
BASE = np.interp(NODOS_H * 3600.0, _t_ref, _T_ref)


def curva_ref():
    return _t_ref.astype(float), _T_ref.astype(float)


def curva_desde_x(x):
    """x = [correcciones: T en NV nodos, s]. Es la curva de referencia COMPLETA (arranque incluido) estirada s veces
    en el tiempo, más una corrección lineal entre nodos (x - valor de referencia). Con x = BASE y s = 1 la reproduce."""
    s = x[NV]
    h_ref = np.unique(np.concatenate([_t_ref / 3600.0, NODOS_H]))
    T = np.interp(h_ref * 3600.0, _t_ref, _T_ref)
    if np.any(np.abs(x[:NV] - BASE) > 1e-9):
        corr = np.interp(h_ref, np.concatenate([[0.0], NODOS_H, [H_REF_MESETA]]), np.concatenate([[0.0], x[:NV] - BASE, [0.0]]))
        T = np.maximum.accumulate(np.minimum(T + corr, T_GAS_MAX))      # candidatas: el gas no baja en la rampa
    return s * h_ref * 3600.0, np.minimum(T, T_GAS_MAX)


def preparar(bobinas, nr, nz, contacto=None, esc_h=1.0, acero='ACERO_1006'):
    n = len(bobinas); H = S.h_por_bobina(n, esc_h); mat = G[acero]
    ev = G['_entalpia_volumetrica'](mat); lam = np.array(mat['lambda'], float); lg = np.asarray(G['_lam_tab'], float)
    eps, tan, bb = S.parametros_contacto(contacto)
    geo = [S.geometria(a, w, nr, nz) for a, _, w in bobinas]
    kf = np.array([[e / 1000.0, bb, eps, G['psi'], G['sigma'], G['sigma_p'], tan] for _, e, _ in bobinas])
    dt = 10.0; rc_min = np.min(np.diff(ev))
    for k, (r, dr, Az, al, gr, gz, _) in enumerate(geo):
        Gm = np.zeros((nr, nz)); Gm[:-1] += 40.0 * gr; Gm[1:] += 40.0 * gr; Gm[:, :-1] += lam.max() * gz; Gm[:, 1:] += lam.max() * gz
        Gm[0] += H[k, 0] * 2 * np.pi * r[0] * al; Gm[-1] += H[k, 1] * 2 * np.pi * r[-1] * al; Gm[:, 0] += H[k, 2] * Az; Gm[:, -1] += H[k, 3] * Az
        dt = min(dt, 0.9 * float(np.min(rc_min * np.outer(Az, al) / Gm)))
    dt = MUESTRA_S / np.ceil(MUESTRA_S / dt)          # que las muestras caigan en pasos exactos
    return dict(n=n, nr=nr, nz=nz, H=H, lam=lam, ev=ev, lg=lg, dt=float(dt), kf=kf,
                r=np.stack([g[0] for g in geo]), dr=np.array([g[1] for g in geo]), Az=np.stack([g[2] for g in geo]),
                al=np.stack([g[3] for g in geo]), gr=np.stack([g[4] for g in geo]), gz=np.stack([g[5] for g in geo]))


@njit
def _ciclo(tc, Tc, H, dt, lam, ev, lg, r, dr, kf, Az, al, gr, gz, cada, max_m, frio, cal, nr, nz):
    """Calienta hasta que todos los nodos llegan a 635 °C y luego 1 h. Devuelve (muestras usadas, hora en 635)."""
    n = H.shape[0]
    T = np.full((n, nr, nz), 25.0); Tn = T.copy()
    lr = np.empty((nr, nz)); lz = np.empty((nr, nz)); Q = np.empty((nr, nz))
    t = 0.0; paso = 0; t635 = -1.0
    for k in range(n):
        frio[0, k] = 25.0; cal[0, k] = 25.0
    m = 1
    while m < max_m:
        Tg = np.interp(t, tc, Tc)
        minimo = 1e9
        for k in range(n):
            _paso(T[k], Tn[k], Tg, H[k], dt, lam, ev, lg, r[k], dr[k], kf[k], Az[k], al[k], gr[k], gz[k], lr, lz, Q)
            T[k] = Tn[k]
            minimo = min(minimo, T[k].min())
        t += dt; paso += 1
        if t635 < 0 and minimo >= T_UMBRAL:
            t635 = t
        if paso % cada == 0:
            for k in range(n):
                frio[m, k] = T[k].min(); cal[m, k] = T[k].max()
            m += 1
        if t635 >= 0 and t >= t635 + PERMANENCIA_H * 3600.0:
            break
    return m, t635 / 3600.0 if t635 >= 0 else -1.0


def simular(P, curva):
    tc, Tc = curva
    cada = int(round(MUESTRA_S / P['dt'])); max_m = int(T_MAX_SIM_H * 3600 / MUESTRA_S) + 2
    frio = np.empty((max_m, P['n'])); cal = np.empty((max_m, P['n']))
    m, h635 = _ciclo(np.asarray(tc, float), np.asarray(Tc, float), P['H'], P['dt'], P['lam'], P['ev'], P['lg'], P['r'], P['dr'], P['kf'],
                     P['Az'], P['al'], P['gr'], P['gz'], cada, max_m, frio, cal, P['nr'], P['nz'])
    frio, cal = frio[:m], cal[:m]
    return dict(horas=(h635 + PERMANENCIA_H) if h635 >= 0 else T_MAX_SIM_H + 1.0, llego=h635 >= 0, frio=frio, cal=cal)


def _bins(T, ancho):
    return np.clip((T / ancho).astype(int), 0, int(750 / ancho) - 1)


def _envolvente(x, v, ancho):
    env = np.full(int(750 / ancho), np.nan)
    for k, val in zip(_bins(x, ancho), v):
        env[k] = val if np.isnan(env[k]) else max(env[k], val)
    ok = np.where(~np.isnan(env))[0]
    for k in np.where(np.isnan(env))[0]:
        env[k] = env[ok[np.argmin(np.abs(ok - k))]]
    return env


def series(res):
    dT = res['cal'] - res['frio']
    rampa = np.diff(res['cal'], axis=0) / (MUESTRA_S / 3600.0)
    medio = 0.5 * (res['cal'][1:] + res['cal'][:-1])
    return res['frio'], dT, medio, rampa


def limites(ref, ancho=ANCHO_BIN):
    frio, dT, medio, rampa = series(ref); n = frio.shape[1]
    return dict(ancho=ancho, dT=[_envolvente(frio[:, i], dT[:, i], ancho) for i in range(n)],
                rampa=[_envolvente(medio[:, i], rampa[:, i], ancho) for i in range(n)], caliente=ref['cal'].max(axis=0))


def excesos(res, lim, kappa):
    """Máximo exceso sobre cada límite (en sus unidades, ya descontada la tolerancia)."""
    frio, dT, medio, rampa = series(res); a = lim['ancho']; e = dict(dT=0.0, rampa=0.0, caliente=0.0)
    for i in range(frio.shape[1]):
        e['dT'] = max(e['dT'], float(np.max(dT[:, i] - kappa * lim['dT'][i][_bins(frio[:, i], a)])) - TOL['dT'])
        e['rampa'] = max(e['rampa'], float(np.max(rampa[:, i] - kappa * lim['rampa'][i][_bins(medio[:, i], a)])) - TOL['rampa'])
    e['caliente'] = max(0.0, float(np.max(res['cal'].max(axis=0) - lim['caliente'])) - TOL['caliente'])
    return e


def puntaje(res, lim, kappa, horas_ref):
    e = excesos(res, lim, kappa)
    pen = sum(e[k] / ESCALA[k] + (e[k] / ESCALA[k]) ** 2 for k in e)
    factible = res['llego'] and all(v <= 1e-9 for v in e.values())
    return res['horas'] / horas_ref + 0.5 * pen + (0.0 if res['llego'] else 10.0), factible


def proponer(x, amp, rng):
    """Multiplica una variable al azar por b ~ U(1-amp, 1+amp), o mueve un bloque de nodos junto."""
    for _ in range(100):
        y = x.copy()
        if rng.random() < 0.15:                        # bloque: los nodos desde uno al azar
            k = rng.integers(NV); y[k:NV] = y[k:NV] * rng.uniform(1 - amp / 2, 1 + amp / 2)
        else:
            k = rng.integers(NV + 1); y[k] = y[k] * rng.uniform(1 - amp, 1 + amp)
        y[:NV] = np.maximum.accumulate(np.clip(y[:NV], T0_GAS, T_GAS_MAX))
        y[NV] = min(max(y[NV], 0.4), 5.0)
        if np.max(np.abs(y - x)) > 1e-6:
            return y
    return x.copy()


def recocido(P, lim, horas_ref, kappa, semilla, x0, n_iter):
    rng = np.random.default_rng(semilla)
    x = x0.copy(); J, f = puntaje(simular(P, curva_desde_x(x)), lim, kappa, horas_ref)
    mejor = None
    tau0 = 0.02 / -np.log(0.6); tau1 = 0.001 / -np.log(0.01)
    historia = []
    for it in range(n_iter):
        frac = it / max(n_iter - 1, 1)
        tau = tau0 * (tau1 / tau0) ** frac; amp = 0.10 * (0.01 / 0.10) ** frac
        y = proponer(x, amp, rng); r = simular(P, curva_desde_x(y)); Jy, fy = puntaje(r, lim, kappa, horas_ref)
        if fy and (mejor is None or r['horas'] < mejor[0]):
            mejor = (r['horas'], y.copy(), it)
        if Jy <= J or rng.random() < np.exp(-(Jy - J) / tau):
            x, J = y, Jy
        if it % 100 == 99:
            historia.append((it + 1, None if mejor is None else round(mejor[0], 3)))
    return mejor, historia


def cargas_elegidas():
    """Típica (saturación requerida mediana), pesada (peso en el percentil 95) y lenta (requerida en el percentil 95)."""
    cargas = {c['carga']: c for c in S.cargas_cs()}
    t = pd.read_csv(os.path.join(HERE, 'resultados', 'B_por_carga.csv'))
    t['peso'] = [sum(b[2] for b in cargas[k]['bobinas']) for k in t.carga]
    usados = []; salida = []
    for nombre, col, q in (('típica', 'req_actual', 0.50), ('pesada', 'peso', 0.95), ('lenta', 'req_actual', 0.95)):
        orden = (t[col] - t[col].quantile(q)).abs().sort_values().index
        i = next(i for i in orden if t.carga[i] not in usados); k = t.carga[i]; usados.append(k)
        salida.append(dict(nombre=nombre, carga=int(k), n=len(cargas[k]['bobinas']), peso_t=t.peso[i] / 1000, req_cal_h=float(t.req_actual[i]), bobinas=cargas[k]['bobinas']))
    return salida


NR = NZ = 15   # malla de búsqueda; las soluciones se vuelven a evaluar con 21x21


def tarea(arg):
    c, kappa, semilla = arg
    P = preparar(c['bobinas'], NR, NZ)
    ref = simular(P, curva_ref()); lim = limites(ref)
    # arranque: la referencia (kappa >= 1) o una versión más lenta de ella (kappa < 1)
    x0 = np.append(BASE, 1.0 if kappa >= 1 else 3.0)
    mejor, hist = recocido(P, lim, ref['horas'], kappa, semilla, x0, ITER)
    return dict(carga=c['nombre'], kappa=kappa, semilla=semilla, horas_ref=ref['horas'],
                horas=None if mejor is None else mejor[0], x=None if mejor is None else mejor[1].tolist(),
                iter_mejor=None if mejor is None else mejor[2], historia=hist)


def correr():
    os.makedirs(SAL, exist_ok=True)
    cs = cargas_elegidas()
    json.dump(cs, open(f'{SAL}/cargas.json', 'w'), indent=1, default=float)
    tareas = [(c, k, s) for c in cs for k in KAPPAS for s in SEMILLAS]
    with Pool(8) as p:
        filas = []
        for r in p.imap_unordered(tarea, tareas):
            filas.append(r); json.dump(filas, open(f'{SAL}/corridas.json', 'w'), default=float)
            print(f"{len(filas)}/{len(tareas)} {r['carga']} kappa={r['kappa']} semilla={r['semilla']} ref={r['horas_ref']:.2f} mejor={r['horas'] if r['horas'] is None else round(r['horas'], 2)}", flush=True)
    print('CORRIDAS_LISTAS')


if __name__ == '__main__':
    if sys.argv[1:] == ['correr'] or not sys.argv[1:]:
        correr()
