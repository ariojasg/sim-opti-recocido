"""Figuras del reporte, tabla de impacto y carga de ejemplo."""
import os, sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE = os.path.dirname(os.path.abspath(__file__)); R = f'{HERE}/reporte'; DATOS = os.environ['DATOS']
plt.rcParams.update({'font.size': 11, 'axes.titleweight': 'bold', 'axes.grid': True, 'grid.alpha': .3, 'savefig.dpi': 170, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
J = json.load(open(f'{R}/metricas.json'))
AZ, NA, GR, RO = '#1f5f99', '#e07b00', '#666666', '#b2182b'
# F1 diagrama de flujo
fig, ax = plt.subplots(figsize=(11, 8)); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
def caja(x, y, w, h, t, c='#eaf2fb'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08', fc=c, ec=AZ, lw=1.3)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=10.5)
def flecha(a, b): ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='-|>', color=GR, lw=1.5))
caja(0.3, 8.7, 4.4, 1.0, 'ENTRADAS DE LA CARGA\nancho, espesor, peso y posición\nde cada bobina', '#fff3e0'); caja(5.3, 8.7, 4.4, 1.0, 'ENTRADAS DEL PROCESO\ncurva del gas: rampa, meseta\ny enfriamiento', '#fff3e0')
caja(2.5, 7.0, 5, 0.9, 'Geometría de cada bobina y malla radial-axial\nCoeficientes de convección por posición'); flecha((2.5, 8.6), (4.0, 8.0)); flecha((7.5, 8.6), (6.0, 8.0))
caja(2.5, 5.4, 5, 0.9, 'Propiedades según la temperatura de cada celda:\nλ radial equivalente, λ axial, densidad y calor específico'); flecha((5, 6.9), (5, 6.4))
caja(2.5, 3.8, 5, 0.9, 'Balance de energía de cada celda\ny avance de un paso de tiempo'); flecha((5, 5.3), (5, 4.8))
caja(2.5, 2.2, 5, 0.9, '¿Todos los nodos alcanzaron la\ntemperatura de referencia?', '#fdf6d8'); flecha((5, 3.7), (5, 3.2))
ax.plot([7.6, 9.2, 9.2], [2.65, 2.65, 5.85], color=GR, lw=1.5); flecha((9.2, 5.85), (7.6, 5.85)); ax.text(8.45, 2.85, 'No', fontsize=10.5)
caja(1.2, 0.3, 7.6, 1.0, 'SALIDAS\ntemperaturas en el tiempo, saturación requerida, bobina limitante;\ncomparación de los órdenes permitidos', '#e8f5e9'); flecha((5, 2.1), (5, 1.4)); ax.text(5.15, 1.7, 'Sí', fontsize=10.5)
ax.set_title('Diagrama de flujo del modelo determinista'); fig.savefig(f'{R}/f01_flujo.png'); plt.close(fig)
# F2 validación
a = pd.read_csv(f'{R}/validacion_1006_fuentes.csv'); b = pd.read_csv(f'{R}/validacion_1006_adoptado.csv')
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
for ax, k, med, art in ((axs[0], 1, (18.5, 667.2), (18.3, 666.8)), (axs[1], 2, (18.5, 671.2), (18.2, 673.5))):
    ax.plot(a.t_h, a.gas, color=GR, ls=':', label='Gas protector (entrada)'); ax.plot(a.t_h, a[f'centro{k}'], color=NA, ls='--', lw=2, label='Modelo propio, parámetros de las fuentes'); ax.plot(b.t_h, b[f'centro{k}'], color=AZ, lw=2, label='Modelo propio, parámetros adoptados')
    ax.plot(*med, 'o', color=RO, ms=9, label='Máximo medido con termopar'); ax.plot(*art, 's', color='black', mfc='none', ms=10, label='Máximo del modelo del artículo')
    ax.set_title(f'Punto frío, bobina {k}'); ax.set_xlabel('Tiempo (h)'); ax.set_xlim(0, 26.5)
axs[0].set_ylabel('Temperatura (°C)'); axs[0].legend(fontsize=9, loc='lower right'); fig.suptitle('Comparación contra las bobinas SPCC del artículo base (propiedades de SAE 1006)', fontweight='bold'); fig.savefig(f'{R}/f02_validacion.png'); plt.close(fig)
# F3 recristalización
# Q = 522 kJ/mol: valor de calentamiento lento (< 15 °C/min) de Rodríguez Torres et al. (2002). El 259 del mismo
# estudio es de calentamiento rápido, así que no se usa como banda. La forma X(Z) es una simplificación propia.
rc = pd.read_csv(f'{R}/recristalizacion.csv')
fig, ax = plt.subplots(figsize=(11, 5.2))
for punto, col, nom in (('frio', AZ, 'Punto frío'), ('caliente', NA, 'Punto caliente')):
    for Tref, ls in ((600, '-'), (650, '--')):
        ax.plot(rc.t_h, 100 * rc[f'{punto}_{Tref}_522'], color=col, ls=ls, lw=2, label=f'{nom}, 99 % tras 1 h a {Tref} °C')
        v = rc[f'{punto}_{Tref}_522'].values; print(punto, Tref, 't99 h', round(float(rc.t_h[np.argmax(v >= .99)]), 2), 'final', round(float(v[-1]), 5))
ax.set_xlim(0, 26.5); ax.set_xlabel('Tiempo (h)'); ax.set_ylabel('Fracción recristalizada estimada (%)'); ax.set_title('Fracción recristalizada ilustrativa, bobina 1 del artículo (Q = 522 kJ/mol)'); ax.legend(fontsize=9); fig.savefig(f'{R}/f03_recristalizacion.png'); plt.close(fig)
# F4 distribuciones
c = pd.read_pickle(f'{DATOS}/cargas.pkl')
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
axs[0].hist((c.t_neto / 60).clip(upper=65), bins=40, color=AZ); axs[0].set_xlabel('Tiempo neto (h; los mayores a 65 se agrupan)'); axs[0].set_ylabel('Cargas'); axs[0].set_title('Tiempo neto')
axs[1].hist(c.t_sat[c.t_sat.between(400, 700)] / 60, bins=np.arange(6.5, 11.9, 0.2), color=NA); axs[1].set_xlabel('Saturación (h; valores de 400 a 700 min)'); axs[1].set_title('Saturación')
axs[2].hist(c.peso_carga / 1000, bins=30, color=GR); axs[2].set_xlabel('Peso de la carga (t)'); axs[2].set_title('Peso de carga'); fig.savefig(f'{R}/f04_distribuciones.png'); plt.close(fig)
# F5 correlaciones
nom = {'peso_carga': 'Peso de la carga', 'od_med': 'Diámetro medio', 'od_max': 'Diámetro máximo', 'red_med': 'Reducción en frío', 'esp_med': 'Espesor medio', 'n': 'Número de bobinas', 'esp_min': 'Espesor mínimo', 'ancho_med': 'Ancho medio', 'ancho_max': 'Ancho máximo', 'alto': 'Altura apilada'}
cor = pd.DataFrame({'neto': {v: c[v].corr(c.t_neto, method='spearman') for v in nom}, 'sat': {v: c[v][c.t_sat.between(400, 700)].corr(c.t_sat[c.t_sat.between(400, 700)], method='spearman') for v in nom}}).sort_values('neto'); cor.to_csv(f'{R}/correlaciones.csv')
fig, ax = plt.subplots(figsize=(10, 5.4)); y = np.arange(len(cor)); ax.barh(y + .2, cor.neto, .4, color=AZ, label='con tiempo neto'); ax.barh(y - .2, cor.sat, .4, color=NA, label='con tiempo de saturación'); ax.set_yticks(y, [nom[v] for v in cor.index]); ax.axvline(0, color='black', lw=.8); ax.set_xlabel('Correlación de Spearman (sin unidades)'); ax.set_title('Relación de las características de la carga con los tiempos'); ax.legend(); fig.savefig(f'{R}/f05_correlaciones.png'); plt.close(fig)
# F6 predicho contra real
p = pd.read_csv(f'{R}/pred_vs_real.csv')
fig, axs = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True); lim = [p[['real', 'pred', 'std']].min().min() - 1, p[['real', 'pred', 'std']].max().max() + 1]
for ax, col, t, cl in ((axs[0], 'std', 'Tiempo estándar de Ternium', GR), (axs[1], 'pred', 'Modelo lineal robusto', AZ)):
    ax.scatter(p.real, p[col], s=14, alpha=.6, color=cl); ax.plot(lim, lim, 'k--', lw=1); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_title(t); ax.set_xlabel('Tiempo neto real (h)')
axs[0].set_ylabel('Tiempo neto estimado (h)'); fig.suptitle('Estimado contra real en las cargas de prueba (junio)', fontweight='bold'); fig.savefig(f'{R}/f06_pred_real.png'); plt.close(fig)
# F7 importancia
imp = pd.read_csv(f'{R}/importancia.csv').head(8).iloc[::-1]
et = {'peso_carga': 'Peso de la carga', 'base': 'Número de base', 'ancho_med': 'Ancho medio', 'esp_min': 'Espesor mínimo', 'n': 'Número de bobinas', 'red_med': 'Reducción en frío', 'esp_med': 'Espesor medio', 'esp_max': 'Espesor máximo', 'std_h': 'Tiempo estándar', 'horno': 'Número de horno', 'od_med': 'Diámetro medio', 'od_max': 'Diámetro máximo', 'ancho_max': 'Ancho máximo', 'ancho_min': 'Ancho mínimo', 'alto': 'Altura apilada', 'peso_max': 'Peso máximo de bobina', 'acero_c': 'Código de acero', 'n_aceros': 'Número de aceros', 'familia_c': 'Familia de acero'}
fig, ax = plt.subplots(figsize=(10, 4.6)); ax.barh([et.get(v, v) for v in imp['var']], imp.delta_MAE_h, xerr=imp.desv, color=AZ); ax.set_xlabel('Aumento del error absoluto medio al desordenar la variable (h)'); ax.set_title('Importancia de variables del modelo predictivo (prueba)'); fig.savefig(f'{R}/f07_importancia.png'); plt.close(fig)
# F8 optimización
CAL = pd.read_csv(f'{HERE}/resultados/B_calibraciones.csv'); CB = CAL[CAL.calibracion == 'calibrado a la base'].iloc[0]; TU = int(CB.umbral)
B = pd.read_csv(f'{HERE}/resultados/B_por_carga.csv'); U = pd.read_csv(f'{HERE}/resultados/B_por_umbral.csv')
fig, axs = plt.subplots(1, 2, figsize=(14, 4.8)); bins = np.arange(1, 13, 0.5)
axs[0].hist(B.req_actual, bins, alpha=.65, color=GR, label='Orden actual'); axs[0].hist(B.req_mejor, bins, alpha=.65, color=AZ, label='Orden recomendado'); axs[0].axvline(8, color='black', ls='--', label='8 h'); axs[0].set_xlabel('Saturación requerida según el modelo (h)'); axs[0].set_ylabel('Cargas'); axs[0].set_title(f'Distribución a {TU} °C'); axs[0].legend()
axs[1].plot(U.umbral, U.B_orden_medio_h * len(B), 's-', color=AZ, label='Saturación ajustada por carga'); axs[1].plot(U.umbral, U.A_orden_total_h, '^-', color=NA, label='Con mínimo de 8 h'); axs[1].axvline(TU, color=GR, ls=':'); axs[1].set_xlabel('Temperatura de referencia (°C)'); axs[1].set_ylabel('Horas reducidas por reordenar (h)'); axs[1].set_title('Sensibilidad al criterio'); axs[1].legend(); fig.savefig(f'{R}/f08_optimizacion.png'); plt.close(fig)
# F9 determinista contra real
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(8.5, 5.4)); ax.scatter(B.req_actual, B.prog + rng.normal(0, .04, len(B)), s=10, alpha=.5, color=AZ); ax.plot([2, 12], [2, 12], 'k--', lw=1, label='Coincidencia perfecta'); ax.set_xlabel('Saturación requerida por el modelo determinista (h)'); ax.set_ylabel('Saturación registrada por Ternium (h)'); ax.set_title('Modelo determinista contra datos de planta (737 cargas)'); ax.legend(); fig.savefig(f'{R}/f09_det_real.png'); plt.close(fig)
# ---------- impacto ----------
P = J['potencia']; anual = 365 / 122; fe_gas = 56100 * 3.6e-6; fe_el = 0.444
filas = []
for nom_, h4 in (('A: mínimo de 8 h', int(round(CB.A_ahorro_orden_h))), ('B: saturación ajustada, solo efecto del orden', int(round(CB.B_ahorro_orden_h)))):
    ha = h4 * anual; comb = ha * P['combustible_kW'] / 1000; elec = ha * P['ventilador_kW'] / 1000
    filas.append(dict(escenario=nom_, h_4meses=h4, h_anio=ha, h_por_horno=ha / J['hornos'], comb_MWh=comb, elec_MWh=elec, costo_kUSD=(comb * P['precio_comb'] + elec * P['precio_elec']),
                      co2_t=(comb * fe_gas + elec * fe_el), cargas_extra_horno=ha / J['hornos'] / 18, cargas_extra_total=ha / 18, pct_cargas=100 * (ha / 18) / (737 * anual)))
imp_t = pd.DataFrame(filas); imp_t.to_csv(f'{R}/impacto.csv', index=False); print(imp_t.round(3).T.to_string()); print('fe gas kg/kWh', round(fe_gas, 4), '| factor anual', round(anual, 3))
print('USD/h', P['combustible_kW'] * P['precio_comb'] + P['ventilador_kW'] * P['precio_elec'], '| kgCO2/h', P['combustible_kW'] * fe_gas + P['ventilador_kW'] * fe_el)
# ---------- carga de ejemplo ----------
sys.path.insert(0, HERE); os.environ.setdefault('RUTA_TG', os.path.join(os.path.dirname(HERE), 'Tg_fig10_corregido.csv'))
import sim_cargas as S, ast
g = B.req_actual - B.req_mejor; cand = B[(B.n == 4) & (g.between(1.1, 1.35))]
fila = cand.iloc[(cand.prog - 8).abs().argsort().iloc[0]]
cg = {x['carga']: x for x in S.cargas_cs()}[fila.carga]; orden = ast.literal_eval(fila.mejor_orden) if isinstance(fila.mejor_orden, str) else fila.mejor_orden
filas = []
for i in range(4):
    for et_, o in (('actual', i), ('recomendado', orden[i])):
        an, es, pe = cg['bobinas'][o]; r_o = np.sqrt(pe / (7870 * an / 1000) / np.pi + 0.254 ** 2)
        filas.append(dict(posicion=i + 1, orden=et_, bobina='ABCD'[o], ancho_mm=an, espesor_mm=es, peso_t=pe / 1000, diametro_m=2 * r_o))
e = pd.DataFrame(filas); e.to_csv(f'{R}/ejemplo_carga.csv', index=False); print(e.round(3).to_string(index=False)); print('requerida actual / recomendada (h):', round(fila.req_actual, 2), round(fila.req_mejor, 2), '| programada', round(fila.prog, 2), '| T gas', round(cg['T_gas'], 1))
print(cor.round(2).to_string())
cc = pd.read_pickle(f'{DATOS}/cargas.pkl'); v = cc.t_sat.between(400, 700)
print('neto h: mediana', round(cc.t_neto.median() / 60, 2), 'p5', round(cc.t_neto.quantile(.05) / 60, 2), 'p95', round(cc.t_neto.quantile(.95) / 60, 2), '| peso t mediana', round(cc.peso_carga.median() / 1000, 2), '| sat>490:', int((cc.t_sat[v] > 490).sum()), 'de', int(v.sum()))
