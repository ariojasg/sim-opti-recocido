"""Recristalización ilustrativa, modelo predictivo de Tiempo Neto, comparación y potencia al final de la saturación."""
import os, sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
HERE = os.path.dirname(os.path.abspath(__file__)); R = f'{HERE}/reporte'; DATOS = os.environ['DATOS']
J = {}
# ---------- recristalización ilustrativa (JMAK sobre horas equivalentes) ----------
h = pd.read_csv(f'{R}/validacion_1006_adoptado.csv')
def X_de(T, t, Tref, Q, n=1.0):
    k = np.exp(-Q / 8.314 * (1 / (T + 273.15) - 1 / (Tref + 273.15)))
    Z = np.concatenate([[0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(t))])
    return 1 - np.exp(-np.log(100) * Z ** n)
rec = {'t_h': h.t_h}
for punto, col in (('frio', 'centro1'), ('caliente', 'max1')):
    for Tref in (600, 650):
        for Q in (259, 336, 522):
            rec[f'{punto}_{Tref}_{Q}'] = X_de(h[col].values, h.t_h.values, Tref, Q * 1000)
        rec[f'{punto}_{Tref}_336_n2'] = X_de(h[col].values, h.t_h.values, Tref, 336000, 2.0)
rec = pd.DataFrame(rec); rec.to_csv(f'{R}/recristalizacion.csv', index=False)
def hora(c, x):
    i = np.argmax(rec[c].values >= x); return float(rec.t_h[i]) if rec[c].max() >= x else None
for k in ('frio_600_336', 'frio_650_336', 'caliente_600_336', 'caliente_650_336', 'frio_600_336_n2', 'frio_650_336_n2', 'frio_600_259', 'frio_600_522', 'frio_650_259', 'frio_650_522'):
    J['X_' + k] = dict(t50=hora(k, .5), t99=hora(k, .99), final=float(rec[k].iloc[-1]))
# ---------- modelo predictivo: Tiempo Neto (h) ----------
c = pd.read_pickle(f'{DATOS}/cargas.pkl').sort_values('fecha')
c['neto_h'] = c.t_neto / 60; c['std_h'] = c.t_std / 60
c['acero_c'] = c.acero.astype('category').cat.codes; c['familia_c'] = c.familia.astype('category').cat.codes
geo = ['peso_carga', 'n', 'alto', 'ancho_med', 'ancho_max', 'ancho_min', 'esp_med', 'esp_min', 'esp_max', 'od_med', 'od_max', 'peso_max', 'red_med', 'acero_c', 'n_aceros', 'familia_c', 'horno', 'base']
tr = c[(c.fecha.dt.month < 6) & (c.neto_h < 4000 / 60)]; te = c[c.fecha.dt.month == 6]
def modelo(nombre):
    if nombre == 'Lineal robusto': return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), HuberRegressor(alpha=1.0, max_iter=3000))
    if nombre == 'Bosque aleatorio': return make_pipeline(SimpleImputer(strategy='median'), RandomForestRegressor(500, min_samples_leaf=8, max_features=0.5, random_state=0, n_jobs=-1))
    return HistGradientBoostingRegressor(loss='absolute_error', max_depth=3, learning_rate=0.03, max_iter=300, min_samples_leaf=20, random_state=0)
def met(y, p): e = y - p; return dict(R2=r2_score(y, p), RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))))
filas = [dict(modelo='Tiempo estándar de Ternium', cv_MAE=float(np.mean(np.abs(tr.neto_h - tr.std_h))), **{f'ent_{k}': v for k, v in met(tr.neto_h, tr.std_h).items()}, **{f'pru_{k}': v for k, v in met(te.neto_h, te.std_h).items()})]
ajustados = {}
for nom in ('Lineal robusto', 'Bosque aleatorio', 'Potenciación de gradiente'):
    cv = []
    for a, b in KFold(5, shuffle=True, random_state=0).split(tr):
        m = modelo(nom).fit(tr.iloc[a][geo + ['std_h']], tr.iloc[a].neto_h); cv.append(np.mean(np.abs(tr.iloc[b].neto_h - m.predict(tr.iloc[b][geo + ['std_h']]))))
    m = modelo(nom).fit(tr[geo + ['std_h']], tr.neto_h); ajustados[nom] = m
    filas.append(dict(modelo=nom, cv_MAE=float(np.mean(cv)), **{f'ent_{k}': v for k, v in met(tr.neto_h, m.predict(tr[geo + ['std_h']])).items()}, **{f'pru_{k}': v for k, v in met(te.neto_h, m.predict(te[geo + ['std_h']])).items()}))
tm = pd.DataFrame(filas); tm.to_csv(f'{R}/metricas_predictivo.csv', index=False); print(tm.round(3).to_string(index=False))
elegido = tm.iloc[1:].sort_values('cv_MAE').modelo.iloc[0]; print('elegido por validación cruzada en entrenamiento:', elegido)
m = ajustados[elegido]; Xte = te[geo + ['std_h']]
pi = permutation_importance(m, Xte, te.neto_h, n_repeats=100, random_state=0, scoring='neg_mean_absolute_error')
imp = pd.DataFrame(dict(var=Xte.columns, delta_MAE_h=pi.importances_mean, desv=pi.importances_std)).sort_values('delta_MAE_h', ascending=False); imp.to_csv(f'{R}/importancia.csv', index=False)
print(imp.head(8).round(4).to_string(index=False))
pd.DataFrame(dict(real=te.neto_h, pred=m.predict(Xte), std=te.std_h)).to_csv(f'{R}/pred_vs_real.csv', index=False)
J.update(elegido=elegido, n_total=len(c), n_ent=len(tr), n_pru=len(te))
# ---------- comparación determinista / predictivo / real en las mismas cargas CS ----------
B = pd.read_csv(f'{HERE}/resultados/B_por_carga.csv').set_index('carga'); base = pd.read_csv(f'{HERE}/resultados/cargas_base.csv'); base = base[base.acero == 1006].set_index('carga')
cs = c.join(B[['req_actual']], how='inner').join(base[['frio_ini', 'frio_fin']])
a = cs[(cs.fecha.dt.month < 6) & (cs.neto_h < 4000 / 60)]; b = cs[cs.fecha.dt.month == 6]
comp = [dict(enfoque='Tiempo estándar de Ternium', **met(b.neto_h, b.std_h))]
def lin(vars_):
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), HuberRegressor(alpha=0.0001, max_iter=5000)).fit(a[vars_], a.neto_h).predict(b[vars_])
comp.append(dict(enfoque='Determinista calibrado (saturación requerida y T fría)', **met(b.neto_h, lin(['req_actual', 'frio_ini']))))
mm = modelo(elegido).fit(a[geo + ['std_h']], a.neto_h)
comp.append(dict(enfoque=f'Predictivo ({elegido.lower()})', **met(b.neto_h, mm.predict(b[geo + ['std_h']]))))
mh = modelo(elegido).fit(a[geo + ['std_h', 'req_actual', 'frio_ini']], a.neto_h)
comp.append(dict(enfoque='Híbrido (predictivo con salidas del determinista)', **met(b.neto_h, mh.predict(b[geo + ['std_h', 'req_actual', 'frio_ini']]))))
comp = pd.DataFrame(comp); comp.to_csv(f'{R}/comparacion_neto.csv', index=False); print('\ncomparación en junio, cargas CS:', len(a), 'ajuste,', len(b), 'prueba'); print(comp.round(3).to_string(index=False))
sat = met(cs.t_sat / 60, cs.req_actual)
J['sat_det_vs_prog'] = dict(sat, sesgo=float((cs.req_actual - cs.t_sat / 60).mean()), rho=float(cs.req_actual.corr(cs.t_sat, method='spearman')), mae_constante8=float(np.mean(np.abs(cs.t_sat / 60 - 8))), n=len(cs))
J.update(n_comp_ent=len(a), n_comp_pru=len(b))
# ---------- potencia al final de la saturación (para impacto) ----------
sys.path.insert(0, HERE)
os.environ.setdefault('RUTA_TG', os.path.join(os.path.dirname(HERE), 'Tg_fig10_corregido.csv'))
import sim_cargas as S
G = S.G; cargas = S.cargas_cs(); rng = np.random.default_rng(3); mat = G['ACERO_1006']; ev = G['_entalpia_volumetrica'](mat); Tf = G['_T_fino']
P = []
for i in rng.choice(len(cargas), 25, replace=False):
    cg = cargas[i]; n = len(cg['bobinas']); H = S.h_por_bobina(n); lam = np.array(mat['lambda'], float); lg = np.asarray(G['_lam_tab'], float)
    geo_ = [S.geometria(a_, w, 21, 21) for a_, _, w in cg['bobinas']]
    kf = [np.array([e / 1000, G['b'], G['epsilon'], G['psi'], G['sigma'], G['sigma_p'], G['TAN_THETA']]) for _, e, _ in cg['bobinas']]
    t_r, T_r = S.rampa(cg['T_gas']); T = [np.full((21, 21), 25.0) for _ in range(n)]; Tn = [x.copy() for x in T]; lr = np.empty((21, 21)); lz = lr.copy(); Q = lr.copy(); t = 0.0; E = {}
    for marca in (t_r[-1] + 7 * 3600, t_r[-1] + 9 * 3600):
        while t < marca:
            g_ = np.interp(t, t_r, T_r) if t <= t_r[-1] else cg['T_gas']
            for k in range(n):
                r_, dr_, Az, al, gr, gz, _ = geo_[k]
                S._paso(T[k], Tn[k], g_, H[k], 8.0, lam, ev, lg, r_, dr_, kf[k], Az, al, gr, gz, lr, lz, Q); T[k], Tn[k] = Tn[k], T[k]
            t += 8.0
        E[marca] = (t, sum(float(np.sum(np.outer(geo_[k][2], geo_[k][3]) * np.interp(T[k], Tf, ev))) for k in range(n)), cg['T_gas'])
    (t1, e1, Tg_), (t2, e2, _) = E.values()
    P.append(((e2 - e1) / (t2 - t1) / 1000, G['U_PERDIDAS'] * G['A_CAMPANA'] * (Tg_ - 25) / 1000))
P = np.array(P); q_bob, q_perd = P[:, 0].mean(), P[:, 1].mean()
J['potencia'] = dict(q_bobinas_kW=float(q_bob), q_perdidas_kW=float(q_perd), combustible_kW=float((q_bob + q_perd) / G['ETA_CALENTADOR']), ventilador_kW=float(G['P_VENTILADOR_KW']),
                     eta=G['ETA_CALENTADOR'], U=G['U_PERDIDAS'], precio_comb=G['PRECIO_COMBUSTIBLE_USD_KWH'], precio_elec=G['PRECIO_ELECTRICIDAD_USD_KWH'])
d = pd.read_pickle(f'{DATOS}/d.pkl'); J['hornos'] = int(d.horno.nunique())
json.dump(J, open(f'{R}/metricas.json', 'w'), indent=1, default=float); print(json.dumps(J, indent=1, default=float))
