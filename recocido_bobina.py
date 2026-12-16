import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm.auto import tqdm
from CoolProp.CoolProp import PropsSI

# =============================================================================
# [CAMBIO 18] CASO DE REFERENCIA (todo lo que se puede cambiar cuando haya datos reales)
# Origen de cada valor:  [TERNIUM] dato recibido | [TABLA] propiedades proporcionadas |
#                        [ARTÍCULO] Yang et al. 2025 / dato previo | [SUPUESTO] sin dato de planta
# =============================================================================
# ---- Carga ----
D_INTERIOR = 0.508            # m     [TERNIUM]
D_EXTERIOR = 1.829            # m     [TERNIUM] es el MÁXIMO; se usa como carga de referencia [SUPUESTO]
ANCHO_BOBINA = 0.914          # m     [SUPUESTO] dentro del rango [TERNIUM] 0.720-1.320 (es la altura de cada bobina)
S = 0.001725                  # m     [SUPUESTO] espesor de lámina, dentro del rango [TERNIUM] 0.30-3.49 mm
# Propiedades del acero SAE 1006 y 1010 [TABLA]: ver ACERO_1006 y ACERO_1010 más abajo.

# ---- Operación ----
# Meseta del gas: 1,265 °F = 685 °C [TERNIUM] ("saturación del gas que no está en contacto directo con los rollos").
# [SUPUESTO] representa al gas que calienta las bobinas. La rampa hasta la meseta es la del CSV [SUPUESTO].
# Comparación: 716.302 (meseta de la curva del CSV).
T_MESETA_GAS = float(os.environ.get('T_MESETA_GAS', 685.0))
# Umbral de recocido: temperatura de contacto 1,175 °F = 635 °C [TERNIUM].
# AMBIGÜEDAD: Ternium no indica cuándo se mide ni que sea un mínimo para todo el rollo. [SUPUESTO] se adopta
# como umbral para TODOS los nodos de TODAS las bobinas. No garantiza recristalización ni propiedades.
T_UMBRAL = float(os.environ.get('T_UMBRAL', 635.0))
# Permanencia FIJA de 1 h [SUPUESTO]: empieza cuando el último nodo llega al umbral; al cumplirse se apaga el
# calentador. (Los nodos que llegaron antes, y el enfriamiento, suman más tiempo físico sobre el umbral.)
T_PERMANENCIA_H = float(os.environ.get('T_PERMANENCIA_H', 1.0))
# Punto de comparación con el contacto: ~25 in radiales desde la superficie interior, primer rollo.
# [TERNIUM], interpretado como radial y "primer rollo" = bobina 1 (la de abajo) [SUPUESTO]; altura desconocida.
DIST_PUNTO_CONTACTO = 25 * 0.0254   # m
# Temperatura programada 1,650 °F [TERNIUM]: no se usa (no se sabe qué controla).

# ---- Convección (valores base; el reparto por bobina es el del [ARTÍCULO]) ---- [SUPUESTO]
h_z_top_base = 40.0           # W/(m2 K)
h_z_bot_base = 50.0
h_r_in_base = 150.0
h_r_out_base = 150.0
Xi = 1.0

# ---- Contacto entre vueltas ----
# [CAMBIO 19] Parámetros alineados con las fuentes para que conducción y mecánica usen la MISMA separación b(P).
#   Park et al., ISIJ Int. 38 (1998) 1262, Tabla 1 y Ec. 10 (datos de bobina LAMINADA EN CALIENTE, con óxido);
#   la Ec. de b(P) coincide con la Ec. 15 de Yang et al. 2025. Para volver a los valores previos:
#   PARAMETROS_CONTACTO='anterior' (emisividad 0.08554, pendiente 0.200 por correlación y b = 24.7 um, k = 0.005).
# [CAMBIO 22] Se vuelve a 'anterior' como valor por defecto: contra los termopares de Yang et al. (2025) deja
# menor error (22.5 vs 27.9 °C con SAE 1006). OJO: es una elección por ajuste contra ese mismo artículo, así que la
# comparación deja de ser una validación independiente; la emisividad 0.08554 sigue siendo dudosa (ver abajo).
# [CAMBIO 23] 'yang' (por defecto): como 'anterior' pero con la holgura que publica Yang et al. (2025), ec. 15,
# b = 42.7e-6 exp(-0.05 P). Contra sus termopares, el error medio cambia solo ~0.5 °C frente a 24.7/0.005 (que no
# tiene fuente identificada). Emisividad 0.08554 de Yang; la pendiente 0.200 sale de una correlación.
PARAMETROS_CONTACTO = os.environ.get('PARAMETROS_CONTACTO', 'yang')
sigma_p = 3.2215e-6           # rugosidad, m                                   [Park 1998 / Yang 2025]
P_pa = 8 * 10 ** 6            # presión de contacto de referencia, Pa           [Yang 2025]
H = 1133.86 * 10 ** 6         # dureza, Pa                                      [Park 1998 / Yang 2025]
if PARAMETROS_CONTACTO == 'fuentes':
    epsilon = 0.8             # emisividad [Park 1998]. (Yang 2025 asigna 0.08554 a la emisividad: se cree un cruce)
    TAN_THETA = 0.08554       # pendiente media de la rugosidad [Park 1998]
    B0_UM, KB_MPA = 42.7, 5e-2        # b(P) = B0 exp(-KB P); b en um, P en MPa [Park 1998 y Yang 2025]
elif PARAMETROS_CONTACTO == 'yang':
    epsilon = 0.08554
    TAN_THETA = 0.125 * (sigma_p * 1e6) ** 0.402
    B0_UM, KB_MPA = 42.7, 5e-2
elif PARAMETROS_CONTACTO == 'anterior':
    epsilon = 0.08554
    TAN_THETA = 0.125 * (sigma_p * 1e6) ** 0.402
    B0_UM, KB_MPA = 24.7, 5e-3
else:
    raise ValueError("PARAMETROS_CONTACTO debe ser 'yang', 'fuentes' o 'anterior'")

# ---- Mecánica (esfuerzos térmicos) ---- [CAMBIO 20]
# E(T) y expansión térmica: EN 1993-1-2:2005 (Tabla 3.1 y Ec. 3.1a). Es norma de diseño contra INCENDIO para
# acero estructural, no una medición de lámina 1006/1010.
E_MODO = os.environ.get('E_MODO', 'EN1993')     # 'EN1993' o 'constante' (cota rígida: E20 a toda T)
E_20 = 210e9                                     # Pa, módulo a 20 °C
NU = float(os.environ.get('NU', 0.3))            # coeficiente de Poisson [SUPUESTO]
# Estado inicial de presión entre vueltas:
#   'uniforme'  : p0 = P_pa en toda la bobina (referencia del modelo térmico; no es un estado mecánico en equilibrio)
#   'enrollado' : SIGMA_ENROLLADO * ln(R_ext/r) menos la descarga al retirar el mandril (p = 0 en ambas superficies)
P0_MODO = os.environ.get('P0_MODO', 'uniforme')
SIGMA_ENROLLADO = float(os.environ.get('SIGMA_ENROLLADO', 30e6))   # Pa [SUPUESTO] (30-50 MPa en la literatura)
E_ABIERTO = float(os.environ.get('E_ABIERTO', 10e6))   # Pa, rigidez residual numérica de vueltas separadas
INTERVALO_MEC_S = float(os.environ.get('INTERVALO_MEC_S', 600.0))  # cada cuánto se resuelve la mecánica
# ACOPLAMIENTO='0': conducción con P_pa fija (la mecánica solo se calcula). '1': lambda_r usa la presión calculada.
ACOPLAMIENTO = os.environ.get('ACOPLAMIENTO', '0') == '1'
P_MIN_ACOPLE = float(os.environ.get('P_MIN_ACOPLE', 0.05e6))   # Pa, piso numérico de presión en lambda_r
# ---- Fluencia (creep) ---- [CAMBIO 21]
#   'ninguna'     : solo elástico (referencia)
#   'hierro_alfa' : escenario de relajación RÁPIDA (hierro alfa puro)
#   'crmov'       : escenario de relajación LENTA (acero ferrítico 1%Cr-Mo-V, aleado para resistir fluencia)
# NINGUNO es SAE 1006/1010 y no se puede garantizar que el comportamiento real quede entre ambos.
CREEP_MODO = os.environ.get('CREEP_MODO', 'ninguna')

# Pegado
T_ADHESION = float(os.environ.get('T_ADHESION', 600.0))   # °C, arriba de esto se vigila la presión [NO VERIFICADO]
SIGMA_CRITICA = float(os.environ['SIGMA_CRITICA_MPA']) * 1e6 if os.environ.get('SIGMA_CRITICA_MPA') else None
# ^ presión crítica de pegado sigma_r* (Bai et al. 2017): se obtiene en laboratorio. SIN VALOR por defecto.

# ---- Uniformidad: horas equivalentes a una temperatura de referencia ----
# Z = integral exp[-Q/R (1/T - 1/T_ref)] dt (h). Con Z >= 1 en un nodo, ese nodo acumuló la activación térmica
# de 1 h a T_ref (si un solo proceso con energía Q domina).
T_REF_EQUIV = (600.0, 650.0)                  # °C
Q_EQUIV = (259e3, 336e3, 522e3)               # J/mol (Rodríguez Torres et al. 2002, acero 0.03 %C)

# ---- Horno ----
D_CAMPANA = 2.451             # m        [ARTÍCULO/proporcionado]
H_CAMPANA = 5.250             # m        [ARTÍCULO/proporcionado]
Q_VOL_FT3_MIN = 52000.0       # ft3/min  [proporcionado], a condiciones reales [SUPUESTO]
ETA_CALENTADOR = 0.65         # [SUPUESTO] calor al gas / energía del combustible (posiblemente optimista)
U_PERDIDAS = 1.0              # W/(m2 K) [SUPUESTO] pérdidas por campana sobre (T_gas - T_amb)
T_AMBIENTE = 25.0             # °C       [SUPUESTO]
P_VENTILADOR_KW = 100.0       # kW       [SUPUESTO] ventilador de recirculación
PRECIO_COMBUSTIBLE_USD_KWH = 0.025   # [SUPUESTO]
PRECIO_ELECTRICIDAD_USD_KWH = 0.10   # [SUPUESTO]
# =============================================================================

# -- 1. Cargar datos de temperatura del gas e interpolar --
RUTA_TG = os.environ.get('RUTA_TG', '/content/Tg_fig10_corregido.csv')   # [CAMBIO] ruta configurable (CSV sin la falla de las 3 h)
df_tg = pd.read_csv(RUTA_TG)

t_col = df_tg.columns[0]
T_col = df_tg.columns[1]

t_puntos = df_tg[t_col].values
T_puntos = df_tg[T_col].values

if t_puntos.max() < 100:
    t_puntos_seg = t_puntos * 3600.0
else:
    t_puntos_seg = t_puntos

# [CAMBIO 18] Meseta del gas configurable: la rampa del CSV se sigue hasta T_MESETA_GAS (se inserta el punto de
# cruce) y ningún punto de la curva la supera; la rama de bajada queda como en el CSV por debajo de ese valor.
if T_MESETA_GAS > T_puntos.max() + 0.01:
    raise ValueError(f'T_MESETA_GAS = {T_MESETA_GAS} supera el máximo del CSV ({T_puntos.max():.1f} °C)')
if T_MESETA_GAS < T_puntos.max() - 0.01:
    _i = int(np.argmax(T_puntos >= T_MESETA_GAS))
    _t_cruce = np.interp(T_MESETA_GAS, T_puntos[_i - 1:_i + 1], t_puntos_seg[_i - 1:_i + 1])
    t_puntos_seg = np.insert(t_puntos_seg, _i, _t_cruce)
    T_puntos = np.minimum(np.insert(T_puntos, _i, T_MESETA_GAS), T_MESETA_GAS)

idx_max_gas = np.argmax(T_puntos)
t_pico_gas_seg = t_puntos_seg[idx_max_gas]

# [CAMBIO 11] Fin de la meseta del gas = último punto de la curva con T >= FRAC_MESETA * T_max.
# Al alcanzar la temperatura objetivo, el reloj del gas salta a ese punto, de modo que el gas
# empieza a bajar de inmediato (antes continuaba en meseta hasta el final de la misma).
FRAC_MESETA = 0.98
idx_fin_meseta = int(np.where(T_puntos >= FRAC_MESETA * T_puntos[idx_max_gas])[0].max())
t_fin_meseta_seg = t_puntos_seg[idx_fin_meseta]
T_max_gas = T_puntos[idx_max_gas]

def obtener_T_gas_original(t_actual):
    return np.interp(t_actual, t_puntos_seg, T_puntos)

# -- 2. Parámetros de la bobina y constantes físicas --
P_gas = 101325.0  # Pa

# [CAMBIO 1] CoolProp se llamaba en CADA paso de tiempo sobre toda la malla (cuello de botella).
# Ahora se evalúa una sola vez en una tabla 1D y luego se interpola (mismo modelo, ~100x más rápido).
_T_tab_C = np.linspace(0.0, 900.0, 181)
_lam_tab = np.array(PropsSI('L', 'T', _T_tab_C + 273.15, 'P', P_gas, 'Hydrogen'))

def obtener_lambda_g(Tg_C):
    return np.interp(Tg_C, _T_tab_C, _lam_tab)

# [CAMBIO 13] Propiedades del gas (H2) para el balance de energía: también tabuladas una sola vez a
# presión constante P_gas (la "P" de 8 MPa más abajo es la tensión de contacto entre espiras, no la del gas).
_cp_tab = np.array(PropsSI('C', 'T', _T_tab_C + 273.15, 'P', P_gas, 'Hydrogen'))    # J/(kg K)
_rho_tab = np.array(PropsSI('D', 'T', _T_tab_C + 273.15, 'P', P_gas, 'Hydrogen'))   # kg/m3
_h_tab = np.array(PropsSI('H', 'T', _T_tab_C + 273.15, 'P', P_gas, 'Hydrogen'))     # J/kg (monótona creciente)

def cp_gas(Tg_C):
    return np.interp(Tg_C, _T_tab_C, _cp_tab)

def rho_gas(Tg_C):
    return np.interp(Tg_C, _T_tab_C, _rho_tab)

def h_gas(Tg_C):
    return np.interp(Tg_C, _T_tab_C, _h_tab)

def T_de_h_gas(h_val):
    """Inversa de la entalpía: temperatura (°C) del gas con entalpía específica h_val."""
    return np.interp(h_val, _h_tab, _T_tab_C)

# [CAMBIO 2] Geometría de BOBINA: anillo con hueco central (mandril), no cilindro macizo.
# Los diámetros se definen en el bloque CASO DE REFERENCIA.
R_in = D_INTERIOR / 2.0
ANCHO_RADIAL = (D_EXTERIOR - D_INTERIOR) / 2.0
R_out = R_in + ANCHO_RADIAL
h = ANCHO_BOBINA

# 31 x 31 (impar): el nodo del cold spot queda exactamente en el centro geométrico. Convergencia comprobada
# con 47, 61 y 91 nodos y con pasos de 10 a 1.25 s.
Nr = int(os.environ.get('NR', 31))
Nz = int(os.environ.get('NZ', 31))
DT_MAX = float(os.environ.get('DT_MAX', 10.0))   # s; el paso real es min(paso estable, DT_MAX)

r = np.linspace(R_in, R_out, Nr)
z = np.linspace(0, h, Nz)

dr = r[1] - r[0]
dz = z[1] - z[0]

eta = 1.0


sigma = 5.67e-8
P_mpa = P_pa / 1e6
psi = P_pa / (H + P_pa)

def separacion_um(P_mpa_):
    """Separación media entre vueltas b (um) en función de la presión de contacto (MPa)."""
    return B0_UM * np.exp(-KB_MPA * P_mpa_)

b = separacion_um(P_mpa) * 1e-6

T_ref_puntos = np.array([0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0])

# [CAMBIO 15] lambda y rho propias de SAE 1006 y SAE 1010 (tabla proporcionada; puntos de 0 a 800 °C).
# La tabla no trae rho de SAE 1010 a 800 °C: su lista llega a 700 °C y por encima se mantiene ese valor
# (np.interp satura en el último punto; no se extrapola ni se inventa un dato).
# [CAMBIO 16] cp propio de cada acero. La tabla da cp por intervalo de 50 °C: cada valor se coloca en la
# temperatura media del intervalo ('cp_T') y se interpola linealmente. Fuera de los datos se mantiene el
# valor del extremo. OJO: SAE 1010 no tiene datos arriba de 675 °C (se mantiene 825), mientras que
# SAE 1006 sube a 1105 en 725 °C; esa diferencia en la zona de recocido viene de los datos faltantes.
ACERO_1006 = {
    'nombre': 'SAE 1006',
    'lambda': [65.2, 60.2, 54.7, 49.5, 45.2, 40.8, 36.3, 32.5, 28.4],   # W/(m K)
    'rho':    [7879.4, 7849.7, 7817.8, 7784.5, 7751.3, 7714.0, 7675.9, 7637.9, 7573.7],   # kg/m3
    'cp_T':   [75, 175, 225, 275, 375, 475, 575, 675, 725, 875],                         # °C
    'cp':     [481, 519, 536, 553, 595, 662, 754, 867, 1105, 846],                       # J/(kg K)
}
ACERO_1010 = {
    'nombre': 'SAE 1010',
    'lambda': [59.5, 57.6, 53.4, 49.3, 43.7, 40.2, 36.0, 31.8, 28.5],
    'rho':    [7877.2, 7848.4, 7816.8, 7782.3, 7747.7, 7711.8, 7673.8, 7634.2],           # 0-700 °C
    'cp_T':   [75, 175, 225, 275, 325, 375, 425, 575, 675],                              # °C
    'cp':     [448, 498, 519, 536, 565, 590, 649, 729, 825],                             # J/(kg K)
}

def interpolar_cp(T_malla, mat):
    return np.interp(T_malla, mat['cp_T'], mat['cp'])

def interpolar_rho(T_malla, mat):
    return np.interp(T_malla, T_ref_puntos[:len(mat['rho'])], mat['rho'])

def interpolar_lambda_z(T_malla, mat):
    return np.interp(T_malla, T_ref_puntos, mat['lambda'])

def calcular_propiedades_dinamicas_malla(T_malla, T_gas, mat, contacto=None):
    # contacto = None -> presión de referencia (P_pa). contacto = (P_local_Pa, separacion_extra_m) -> acoplado.
    lambda_z_actual = interpolar_lambda_z(T_malla, mat)
    rho_actual = interpolar_rho(T_malla, mat)
    cp_actual = interpolar_cp(T_malla, mat)

    if contacto is None:
        psi_l, b_l = psi, b
    else:
        P_loc, extra_m = contacto
        psi_l = P_loc / (H + P_loc)
        b_l = separacion_um(P_loc / 1e6) * 1e-6 + extra_m

    R_s = S / (2 * lambda_z_actual)
    T_K = T_malla + 273.15                                   # [CAMBIO 4] radiación en Kelvin (antes °C)
    R_r = (2 - epsilon) / (4 * (1 - psi_l) * epsilon * sigma * T_K ** 3)
    R_d = sigma_p * (psi_l ** -0.94) / (1.13 * lambda_z_actual * TAN_THETA)   # [CAMBIO 3] y [CAMBIO 19]

    lambda_g_dinamico = obtener_lambda_g(T_malla)
    R_g_val = b_l / ((1 - psi_l) * lambda_g_dinamico)

    R_tot = 2 * R_s + np.reciprocal((1 / R_r) + (1 / R_g_val) + (1 / R_d))

    # [CAMBIO 5] CAUSA PRINCIPAL del retraso: el numerador era b (~2.4e-5 m) en vez del espesor
    # equivalente de la celda (S + b), igual que el benchmark. Subestimaba lambda_r ~70x.
    lambda_r_actual = (S + b_l) / R_tot
    alfa_r_actual = lambda_r_actual / (rho_actual * cp_actual)
    alfa_z_actual = lambda_z_actual / (rho_actual * cp_actual)

    return alfa_r_actual, alfa_z_actual, lambda_r_actual, lambda_z_actual, rho_actual, cp_actual

idx_r_mid = Nr // 2
idx_z_mid = Nz // 2
# [CAMBIO 17] VOLÚMENES DE CONTROL. La conducción se plantea como balance de energía de cada celda
# alrededor de su nodo (las celdas de borde son de medio ancho):
#     Ev(T_nuevo) = Ev(T_viejo) + dt * Q_neto / V
#   * Q_neto suma el calor por las 4 caras. En las caras internas se usa UN solo flujo para las dos celdas
#     vecinas (lo que sale de una entra a la otra), con lambda = promedio de los dos nodos. Así queda
#     incluido que lambda cambia con la posición (porque depende de T) y la energía se conserva.
#   * Ev = integral de rho*cp dT (entalpía volumétrica): respeta los cambios de cp dentro de cada paso.
#   * En las caras exteriores entra h*A*(T_gas - T). No se agregan resistencias ni factores nuevos.
r_caras = np.concatenate([[r[0]], 0.5 * (r[1:] + r[:-1]), [r[-1]]])   # m, caras radiales de las celdas
A_Z = np.pi * (r_caras[1:]**2 - r_caras[:-1]**2)                      # m2, cara axial (anillo) de cada celda
ALTO_CELDA = np.full(Nz, dz); ALTO_CELDA[0] = ALTO_CELDA[-1] = dz / 2.0
V_CELDA = np.outer(A_Z, ALTO_CELDA)                                   # m3
G_R_GEO = 2.0 * np.pi * r_caras[1:-1][:, None] * ALTO_CELDA[None, :] / dr   # (Nr-1, Nz): área/distancia radial
G_Z_GEO = np.repeat(A_Z[:, None], Nz - 1, axis=1) / dz                      # (Nr, Nz-1): área/distancia axial

# =============================================================================
# [CAMBIO 12] SISTEMA DE 4 BOBINAS APILADAS (Yang et al., Sci. Rep. 15:13362, 2025)
# =============================================================================
# Hipótesis del artículo: gas protector a temperatura uniforme (igual para todas las bobinas) y
# conducción circunferencial despreciable. Cada bobina es una malla (r, z) independiente; lo que
# las diferencia es el caudal de gas que pasa por cada una de sus superficies (Tabla 1 del artículo).
N_BOBINAS = 4
ZETA = 1.0 / 0.909        # 1/zeta = 0.909 (coeficiente de atenuación del caudal, artículo)
EXP_H = 0.8               # h ~ u^0.8 (Dittus-Boelter, Ec. 7): con la misma geometría h ~ Q^0.8

# Coeficientes de distribución del caudal, Ecs. (5) y (6)
fd3 = 1.0 / (2 + N_BOBINAS)
fd2 = ZETA * fd3
fd1 = ZETA * fd2
# Fracción del caudal total Q por cada placa de convección (entre bobinas 1-2, 2-3 y 3-4) y por el canal superior
Q_placa = [fd1, (1 - fd1) * fd2, (1 - fd1) * (1 - fd2) * fd3]
Q_techo = (1 - fd1) * (1 - fd2) * (1 - fd3)
# Fracción del caudal que pasa por las superficies interior/exterior de cada bobina (1 a 4)
Q_lateral = [1.0, 1 - fd1, (1 - fd1) * (1 - fd2), Q_techo]
# Fracción del caudal en la cara superior de cada bobina: placa 1, 2, 3 y canal superior
Q_cara_sup = Q_placa + [Q_techo]

# Coeficientes de convección por bobina y superficie. Se toman los h_base del código como los de la
# superficie con mayor caudal (laterales de la bobina 1 = 100 %; cara superior/inferior con la placa 1)
# y se escalan con el caudal de cada superficie.
H_BOBINAS = []
for i in range(N_BOBINAS):
    H_BOBINAS.append({
        'r_in':  h_r_in_base * Xi * Q_lateral[i] ** EXP_H,
        'r_out': h_r_out_base * Xi * Q_lateral[i] ** EXP_H,
        'z_top': h_z_top_base * Xi * (Q_cara_sup[i] / Q_placa[0]) ** EXP_H,
        # La bobina 1 se apoya en la base del horno (sin placa de convección): cara inferior adiabática
        'z_bot': 0.0 if i == 0 else h_z_bot_base * Xi * (Q_placa[i - 1] / Q_placa[0]) ** EXP_H,
    })
H_MAX_BOBINAS = max(max(hh.values()) for hh in H_BOBINAS)

print("Reparto de caudal (fracción de Q):  placas 1-2-3 =", [round(q, 3) for q in Q_placa],
      "| canal superior =", round(Q_techo, 3), "| laterales =", [round(q, 3) for q in Q_lateral])
for i, hh in enumerate(H_BOBINAS):
    print(f"  Bobina {i + 1}: h_in={hh['r_in']:.0f}  h_out={hh['r_out']:.0f}  "
          f"h_inferior={hh['z_bot']:.0f}  h_superior={hh['z_top']:.0f}  W/(m²K)")


# =============================================================================
# [CAMBIO 13] COSTO ENERGÉTICO DEL GAS PROTECTOR / HORNO
# =============================================================================
# Acople de UNA SOLA VÍA: T_gas sigue siendo condición de borde de las bobinas (no se modifica). El
# balance se calcula con los mismos flujos h*A*(T_gas - T_sup) que ya entran a cada bobina, así que
# ninguna frontera se cuenta dos veces. Convención: Q > 0 = calor del gas hacia el acero.

# Datos del horno y supuestos de energía: ver el bloque CASO DE REFERENCIA al inicio.
Q_VOL = Q_VOL_FT3_MIN * 0.028316846592 / 60.0  # m3/s (volumen real, constante: el flujo másico es rho(T)*Q_VOL)

# ---- SUPUESTOS EDITABLES (no hay dato de planta: reemplazar cuando se tenga) ----
# Eficiencia del calentador (calor entregado al gas / energía del combustible). Campana con gases de
# combustión que salen calientes: orden de 60-70 %; se toma 0.65. SUPUESTO, no verificado contra fuente.
# Pérdidas por campana/aislamiento: U_PERDIDAS [W/(m2 K)] referido a (T_gas - T_amb) y aplicado al área
# exterior de la campana. Con U = 1.0 y T_gas ~ 700 °C el flujo es ~0.7 kW/m2, orden típico de una pared
# aislada con piel exterior a ~70-90 °C (convección natural + radiación ~10-12 W/m2K). SUPUESTO.
A_CAMPANA = np.pi * D_CAMPANA * H_CAMPANA + np.pi * D_CAMPANA**2 / 4.0   # m2 (lateral + tapa)
# Potencia eléctrica del ventilador de recirculación, constante mientras opera el calentamiento.
# Orden de magnitud: Q_VOL*dp/eta = 24.5 m3/s * 3 kPa / 0.7 ~ 100 kW (dp y eta supuestos). SUPUESTO.
# Precios (placeholders en USD; cambiar por los de planta): combustible por kWh térmico y electricidad.
# Volumen libre de gas bajo la campana = volumen de la campana - volumen de las 4 bobinas.
V_BOBINAS = N_BOBINAS * np.pi * (R_out**2 - R_in**2) * h
V_LIBRE_GAS = np.pi / 4.0 * D_CAMPANA**2 * H_CAMPANA - V_BOBINAS

# Volumen de cada celda y entalpía volumétrica del acero (los mismos que usa la ecuación de conducción)
W_VOL = V_CELDA                                                  # m3 por nodo
_T_fino = np.linspace(0.0, 900.0, 901)
def _entalpia_volumetrica(mat):
    rc = interpolar_rho(_T_fino, mat) * interpolar_cp(_T_fino, mat)
    return np.concatenate([[0.0], np.cumsum(0.5 * (rc[1:] + rc[:-1]) * np.diff(_T_fino))])   # J/m3: integral de rho*cp dT

def masa_bobina_kg(mat):
    return float(np.sum(W_VOL) * interpolar_rho(25.0, mat))

_EV_CACHE = {}
def tabla_entalpia(mat):
    if mat['nombre'] not in _EV_CACHE:
        _EV_CACHE[mat['nombre']] = _entalpia_volumetrica(mat)
    return _EV_CACHE[mat['nombre']]

def energia_acero_J(T_malla, mat):
    """Energía (J) de UNA bobina respecto de 25 °C: integral de volumen de [Ev(T) - Ev(25)]."""
    ev = tabla_entalpia(mat)
    return float(np.sum(W_VOL * (np.interp(T_malla, _T_fino, ev) - np.interp(25.0, _T_fino, ev))))

def flujos_calor_bobina(T, T_gas, hh):
    """Calor (W) que el gas entrega a cada cara de UNA bobina: [r_in, r_out, z_inferior, z_superior].
    Misma convección h*(T_gas - T) de las condiciones de borde, integrada sobre el área (2*pi*r*dz o 2*pi*r*dr)."""
    q_in = hh['r_in'] * 2.0 * np.pi * r[0] * np.sum(ALTO_CELDA * (T_gas - T[0, :]))
    q_out = hh['r_out'] * 2.0 * np.pi * r[-1] * np.sum(ALTO_CELDA * (T_gas - T[-1, :]))
    q_bot = hh['z_bot'] * np.sum(A_Z * (T_gas - T[:, 0]))
    q_top = hh['z_top'] * np.sum(A_Z * (T_gas - T[:, -1]))
    return np.array([q_in, q_out, q_bot, q_top])

def cadena_gas(T_gas, Q_caras):
    """Recorrido del gas por el circuito (diagnóstico; NO realimenta a las bobinas).
    Orden: base -> laterales bobina 1 -> sale placa 1 -> laterales bobina 2 -> placa 2 -> laterales
    bobina 3 -> placa 3 -> laterales bobina 4 -> canal superior -> mezcla -> ventilador/calentador.
    Con entalpía h(T) cada corriente pierde Q/m_i, así que cp(T) variable se incluye de forma exacta y
    la suma cierra: Q_calentador = m*(h(T_gas) - h(T_retorno)) = suma de los Q de las bobinas.
    Devuelve (T_retorno, caída máxima de T_gas entre la entrada y la salida de las corrientes)."""
    m = rho_gas(T_gas) * Q_VOL                                  # kg/s total
    Q_lat = Q_caras[:, 0] + Q_caras[:, 1]                       # r_in + r_out de cada bobina
    Q_pl = [Q_caras[i, 3] + Q_caras[i + 1, 2] for i in range(N_BOBINAS - 1)]   # cara sup. de i + cara inf. de i+1
    h_prin = h_gas(T_gas)
    salidas = []                                                # (flujo másico, entalpía) de cada corriente que sale
    for i in range(N_BOBINAS):
        h_prin = h_prin - Q_lat[i] / (m * Q_lateral[i])
        if i < N_BOBINAS - 1:
            salidas.append((m * Q_placa[i], h_prin - Q_pl[i] / (m * Q_placa[i])))
        else:
            salidas.append((m * Q_techo, h_prin - Q_caras[i, 3] / (m * Q_techo)))
    m_s = np.array([s[0] for s in salidas]); h_s = np.array([s[1] for s in salidas])
    T_ret = float(T_de_h_gas(np.sum(m_s * h_s) / np.sum(m_s)))
    return T_ret, float(T_gas - np.min(T_de_h_gas(h_s)))

print(f"Horno: Q_vol = {Q_VOL:.2f} m3/s ({Q_VOL * 3600:,.0f} m3/h) | V_libre gas = {V_LIBRE_GAS:.1f} m3 | "
      f"A_campana = {A_CAMPANA:.1f} m2 | masa de acero (4 bobinas): "
      + ", ".join(f"{mm['nombre']} = {N_BOBINAS * masa_bobina_kg(mm) / 1000:.1f} t" for mm in (ACERO_1006, ACERO_1010)))


# [CAMBIO 7] Paso de tiempo por criterio de estabilidad (como el benchmark) en vez de dt=1 s fijo.
def calcular_dt_estable(mat):
    """dt < C / (suma de conductancias) en cada celda, barriendo la temperatura (con el mayor h)."""
    T_barrido = np.linspace(0.0, 900.0, 91)
    # con acoplamiento la presión puede subir y con ella lambda_r: se usa una presión alta como cota
    cota = (np.full_like(T_barrido, 200e6), 0.0) if ACOPLAMIENTO else None
    a_r, a_z, l_r, l_z, rho_t, cp_t = calcular_propiedades_dinamicas_malla(T_barrido, 0.0, mat, cota)
    dt_min = np.inf
    for k in range(len(T_barrido)):
        G = np.zeros((Nr, Nz))
        g_r = l_r[k] * G_R_GEO; g_z = l_z[k] * G_Z_GEO
        G[:-1, :] += g_r; G[1:, :] += g_r
        G[:, :-1] += g_z; G[:, 1:] += g_z
        G[0, :] += H_MAX_BOBINAS * 2.0 * np.pi * r[0] * ALTO_CELDA
        G[-1, :] += H_MAX_BOBINAS * 2.0 * np.pi * r[-1] * ALTO_CELDA
        G[:, 0] += H_MAX_BOBINAS * A_Z
        G[:, -1] += H_MAX_BOBINAS * A_Z
        dt_min = min(dt_min, np.min(rho_t[k] * cp_t[k] * V_CELDA / G))
    return 0.9 * dt_min


def calor_neto_celdas(T, T_gas, hh, lambda_r, lambda_z):
    """Calor neto (W) que recibe cada celda: conducción entre vecinas + convección en las caras exteriores."""
    Q = np.zeros_like(T)
    q_r = 0.5 * (lambda_r[1:, :] + lambda_r[:-1, :]) * G_R_GEO * (T[1:, :] - T[:-1, :])   # entra a la celda i desde i+1
    Q[:-1, :] += q_r
    Q[1:, :] -= q_r
    q_z = 0.5 * (lambda_z[:, 1:] + lambda_z[:, :-1]) * G_Z_GEO * (T[:, 1:] - T[:, :-1])
    Q[:, :-1] += q_z
    Q[:, 1:] -= q_z
    Q[0, :] += hh['r_in'] * 2.0 * np.pi * r[0] * ALTO_CELDA * (T_gas - T[0, :])
    Q[-1, :] += hh['r_out'] * 2.0 * np.pi * r[-1] * ALTO_CELDA * (T_gas - T[-1, :])
    Q[:, 0] += hh['z_bot'] * A_Z * (T_gas - T[:, 0])
    Q[:, -1] += hh['z_top'] * A_Z * (T_gas - T[:, -1])
    return Q


def paso_bobina(T_viejo, T_gas, hh, mat, dt, contacto=None):
    """Avanza un paso de tiempo la malla de UNA bobina con sus coeficientes de convección `hh`."""
    _, _, lambda_r, lambda_z, _, _ = calcular_propiedades_dinamicas_malla(T_viejo, T_gas, mat, contacto)
    ev = tabla_entalpia(mat)
    E_nueva = np.interp(T_viejo, _T_fino, ev) + dt * calor_neto_celdas(T_viejo, T_gas, hh, lambda_r, lambda_z) / V_CELDA
    return np.interp(E_nueva, ev, _T_fino)


# =============================================================================
# [CAMBIO 20] ESFUERZOS TÉRMICOS Y DEFORMACIONES (cilindro hueco con rigidez radial dependiente del contacto)
# =============================================================================
# Hipótesis: simetría axial, sigma_z = 0, cada altura z se resuelve por separado, deformaciones pequeñas,
# comportamiento elástico y, opcionalmente, fluencia secundaria ([CAMBIO 21]); sin plasticidad ni fluencia primaria.
# Signos: tensión (+), compresión (-). F = r * (cambio de sigma_r respecto al estado inicial).
#   equilibrio:      sigma_theta = dF/dr
#   compatibilidad:  d(r eps_theta)/dr = eps_r
#   eps_theta = (s_th - NU s_r)/E + eth
#   eps_r     = s_r/E - NU s_th/E + eps_interfaz(sigma_r total) + eth
#   eps_interfaz = [b(p) - b(p0)] / (S + b(p0))            si las vueltas se tocan (p = -sigma_r total >= 0)
#                = [b(0) - b(p0)] / (S + b(p0)) + sigma_r total / E_ABIERTO     si se separan
# Su derivada da la rigidez radial:  1/Er = 1/E + KB b / (S + b).   Bordes libres: F(r_in) = F(r_out) = 0.
# La parte elástica y térmica usa el estado total respecto al inicial (T = 25 °C); la fluencia acumula historia.
T_INICIAL = 25.0
_KE_T = np.array([20.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0])
_KE_V = np.array([1.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.31, 0.13, 0.09])

def modulo_E(T_C):
    if E_MODO == 'constante':
        return E_20 * np.ones_like(T_C)
    return E_20 * np.interp(T_C, _KE_T, _KE_V)

def deformacion_termica(T_C):
    """Alargamiento relativo respecto a 20 °C, EN 1993-1-2 Ec. 3.1a (válida de 20 a 750 °C)."""
    return 1.2e-5 * T_C + 0.4e-8 * T_C ** 2 - 2.416e-4

def presion_inicial():
    if P0_MODO == 'uniforme':
        return np.full(len(r), float(P_pa))
    if P0_MODO == 'enrollado':
        # presión de enrollado sobre un mandril rígido, SIGMA ln(R_ext/r), y después se retira el mandril: la
        # superficie interior queda libre (p = 0). La descarga se resuelve elásticamente (linealizada con la rigidez
        # radial a P_pa y E a 20 °C): F = A r^beta + B r^-beta, beta^2 = E/Er.
        p_m = SIGMA_ENROLLADO * np.log(r[-1] / r)
        Er = 1.0 / (1.0 / E_20 + (KB_MPA / 1e6) * b / (S + b))
        beta = np.sqrt(E_20 / Er)
        a_, c_ = r[0], r[-1]
        descarga = p_m[0] * (a_ / r) * ((r / c_) ** -beta - (r / c_) ** beta) / ((a_ / c_) ** -beta - (a_ / c_) ** beta)
        return np.maximum(p_m - descarga, 0.0)
    raise ValueError("P0_MODO debe ser 'uniforme' o 'enrollado'")

def _interfaz(sr_total, p0):
    """Deformación radial de la interfaz y su derivada respecto a sigma_r total (arreglos (n, Nr))."""
    largo = S + separacion_um(p0 / 1e6) * 1e-6
    b0_l = separacion_um(p0 / 1e6) * 1e-6
    abierto = sr_total > 0.0
    p = np.where(abierto, 0.0, -sr_total)
    bp = separacion_um(p / 1e6) * 1e-6
    eps = (bp - b0_l) / largo + np.where(abierto, sr_total / E_ABIERTO, 0.0)
    deps = np.where(abierto, 1.0 / E_ABIERTO, (KB_MPA / 1e6) * bp / largo)
    return eps, deps

# ---- [CAMBIO 21] Ley de fluencia por potencia (Frost y Ashby, Ecs. 2.20-2.21 y Tabla 8.1) ----
#   gamma_s = A_s * D_eff * mu * b / (k T) * (sigma_s/mu)^n,   D_eff = Dv + 10 a_c D_c / b^2 * (sigma_s/mu)^2
# La Tabla 8.1 da A para esfuerzo y deformación de TRACCIÓN (A_s = 3^((n+1)/2) A), así que
#   eps_eq = A * D_eff * mu * b / (k T) * (sigma_eq/mu)^n,   sigma_s = sigma_eq/sqrt(3)
# Es fluencia SECUNDARIA (sin primaria) y describe al metal: no incluye la relajación de las rugosidades.
_LEYES_FLUENCIA = {
    #               n     A        a_c D0c (m4/s)   modulo de corte
    'hierro_alfa': dict(n=6.9, A=7.0e13, acD0c=1.0e-23, mu='alfa'),
    'crmov':       dict(n=6.0, A=1.1e4,  acD0c=1.0e-24, mu='crmov'),
}
if CREEP_MODO not in ('ninguna',) + tuple(_LEYES_FLUENCIA):
    raise ValueError("CREEP_MODO debe ser 'ninguna', 'hierro_alfa' o 'crmov'")
_BURGERS = 2.48e-10      # m
_K_BOLTZ = 1.380649e-23  # J/K

def _coef_fluencia(T_C, modo):
    """Coeficientes c1, c2 (con sigma en MPa): eps_eq = c1 sigma^n + c2 sigma^(n+2)  [1/s]."""
    ley_ = _LEYES_FLUENCIA[modo]
    T_K = T_C + 273.15
    if ley_['mu'] == 'alfa':     # ferromagnético, con corrección no lineal (nota b de la Tabla 8.1)
        mu = (6.4e4 * (1.0 - 0.81 * (T_K - 300.0) / 1810.0)
              - 3.2e-2 * np.maximum(T_K - 573.0, 0.0) ** 2 - 2.4e-2 * np.maximum(T_K - 923.0, 0.0) ** 2)
    else:
        mu = 8.1e4 * (1.0 - 1.09 * (T_K - 300.0) / 1810.0)
    f_para = 0.5 + 0.5 * (T_K - 1043.0) / (np.abs(T_K - 1043.0) + 20.0)
    Dv = f_para * 1.9e-4 * np.exp(-239e3 / (8.314 * T_K)) + (1.0 - f_para) * 2.0e-4 * np.exp(-251e3 / (8.314 * T_K))
    ac_Dc = ley_['acD0c'] * np.exp(-174e3 / (8.314 * T_K))
    n = ley_['n']
    K = ley_['A'] * (mu * 1e6) * _BURGERS / (_K_BOLTZ * T_K) * mu ** -n
    return K * Dv, K * 10.0 * ac_Dc / _BURGERS ** 2 / (3.0 * mu ** 2), n

def tasa_fluencia(sigma_eq_Pa, T_C, modo):
    """Velocidad de deformación equivalente (1/s) para un esfuerzo equivalente (Pa)."""
    c1, c2, n = _coef_fluencia(T_C, modo)
    s_ = np.minimum(np.abs(sigma_eq_Pa) / 1e6, 2000.0)
    return c1 * s_ ** n + c2 * s_ ** (n + 2)

def _flujo(sa, sb, c1, c2, n):
    """Componentes de la tasa de fluencia con sigma_z = 0 (von Mises) y sus derivadas.
    sa, sb en Pa. Devuelve g_a, g_b (1/s) y dg_a/dsa, dg_a/dsb, dg_b/dsa, dg_b/dsb (1/(s Pa))."""
    A_, B_ = sa / 1e6, sb / 1e6
    seq = np.sqrt(A_ * A_ - A_ * B_ + B_ * B_)
    sq = np.clip(seq, 1e-9, 2000.0)
    phi = c1 * sq ** (n - 1) + c2 * sq ** (n + 1)                       # tasa / sigma_eq
    sdphi = (n - 1) * c1 * sq ** (n - 1) + (n + 1) * c2 * sq ** (n + 1)   # sigma_eq * dphi/dsigma_eq
    na = (2.0 * A_ - B_) / (2.0 * sq); nb = (2.0 * B_ - A_) / (2.0 * sq)
    g_a = phi * (2.0 * A_ - B_) / 2.0; g_b = phi * (2.0 * B_ - A_) / 2.0
    daa = (phi + na * na * sdphi) / 1e6
    dbb = (phi + nb * nb * sdphi) / 1e6
    dab = (-0.5 * phi + na * nb * sdphi) / 1e6
    return g_a, g_b, daa, dab, dab, dbb

def estado_fluencia_inicial():
    """Historia de fluencia de UNA bobina (se guarda entre instantes)."""
    return {'r': np.zeros((Nz, Nr)), 'th': np.zeros((Nz, Nr - 1)), 'eq': np.zeros((Nz, Nr)), 'z_eq': None}

def esfuerzo_inicial(p0):
    """Estado de referencia (sigma_r0, sigma_theta0) en nodos y en puntos medios. Con 'enrollado' es un estado
    en equilibrio, sigma_theta0 = d(r sigma_r0)/dr, y la fluencia actúa sobre el esfuerzo TOTAL. Con 'uniforme'
    la presión de referencia no está en equilibrio: la fluencia actúa solo sobre el CAMBIO de esfuerzo."""
    cero_n, cero_m = np.zeros(Nr), np.zeros(Nr - 1)
    if P0_MODO != 'enrollado':
        return cero_n, cero_n, cero_m, cero_m
    sr0 = -p0
    rs = r * sr0
    st0_n = np.gradient(rs, r[1] - r[0], edge_order=2)
    st0_m = np.diff(rs) / (r[1] - r[0])
    return sr0, st0_n, 0.5 * (rs[1:] + rs[:-1]) / (0.5 * (r[1:] + r[:-1])), st0_m

def resolver_esfuerzos(T, F_ini=None, tol=1e-10, max_it=600, estado=None, dt_cr=0.0, modo_cr=None):
    """Resuelve la mecánica de UNA bobina para el campo T[Nr, Nz]. Devuelve un diccionario de campos.
    Con fluencia: `estado` es la historia acumulada y `dt_cr` el tiempo (s) transcurrido; la fluencia del intervalo
    se integra de forma implícita (Euler hacia atrás) y el nuevo estado se devuelve en 'estado'."""
    modo_cr = CREEP_MODO if modo_cr is None else modo_cr
    hay_cr = modo_cr != 'ninguna' and estado is not None
    Tt = T.T                                              # (nz, nr)
    nz_, nr_ = Tt.shape
    h_r = r[1] - r[0]
    r_med = 0.5 * (r[1:] + r[:-1])
    T_med = 0.5 * (Tt[:, 1:] + Tt[:, :-1])
    E_n, E_m = modulo_E(Tt), modulo_E(T_med)
    eth_n = deformacion_termica(Tt) - deformacion_termica(T_INICIAL)
    eth_m = deformacion_termica(T_med) - deformacion_termica(T_INICIAL)
    p0 = presion_inicial()
    p0_in = p0[1:-1]
    ri = r[1:-1]
    # eps_theta en puntos medios: c_der * F[k+1] + c_izq * F[k] + eth
    c_der = 1.0 / (h_r * E_m) - NU * 0.5 / (r_med * E_m)
    c_izq = -1.0 / (h_r * E_m) - NU * 0.5 / (r_med * E_m)
    n = nr_ - 2
    sr0_n, st0_n, sr0_m, st0_m = esfuerzo_inicial(p0)
    if hay_cr:
        c1_n, c2_n, n_cr = _coef_fluencia(Tt, modo_cr)
        c1_m, c2_m, _ = _coef_fluencia(T_med, modo_cr)

    def residuo(F, filas):
        eth_med = c_der[filas] * F[:, 1:] + c_izq[filas] * F[:, :-1] + eth_m[filas]
        s_r = F[:, 1:-1] / ri
        s_th = (F[:, 2:] - F[:, :-2]) / (2.0 * h_r)
        eps_i, deps = _interfaz(-p0_in + s_r, p0_in)
        eps_r = s_r / E_n[filas, 1:-1] - NU * s_th / E_n[filas, 1:-1] + eps_i + eth_n[filas, 1:-1]
        der = None
        if hay_cr:
            # puntos medios (componente circunferencial) y nodos (componente radial)
            sr_m = 0.5 * (F[:, 1:] + F[:, :-1]) / r_med + sr0_m
            sth_m = (F[:, 1:] - F[:, :-1]) / h_r + st0_m
            g_r, g_t, drr, drt, dtr, dtt = _flujo(sr_m, sth_m, c1_m[filas], c2_m[filas], n_cr)
            eth_med = eth_med + estado['th'][filas] + dt_cr * g_t
            d_th = (dt_cr * dtr, dt_cr * dtt)
            g_rn, _, drr_n, drt_n, _, _ = _flujo(s_r + sr0_n[1:-1], s_th + st0_n[1:-1],
                                                 c1_n[filas, 1:-1], c2_n[filas, 1:-1], n_cr)
            eps_r = eps_r + estado['r'][filas, 1:-1] + dt_cr * g_rn
            der = (d_th[0], d_th[1], dt_cr * drr_n, dt_cr * drt_n)
        R = (r_med[1:] * eth_med[:, 1:] - r_med[:-1] * eth_med[:, :-1]) / h_r - eps_r
        return R, deps, der

    F = np.zeros((nz_, nr_)) if F_ini is None else F_ini.copy()
    todas = np.arange(nz_)
    R, deps, der = residuo(F, todas)
    norma = np.abs(R).max(axis=1)
    idx = np.arange(n)
    for _ in range(max_it):
        act = np.where(norma > tol)[0]
        if act.size == 0:
            break
        J = np.zeros((act.size, n, n))
        E_in = E_n[act, 1:-1]
        # diagonal
        J[:, idx, idx] = (r_med[1:] * c_izq[act, 1:] - r_med[:-1] * c_der[act, :-1]) / h_r - (1.0 / E_in + deps[act]) / ri
        # superdiagonal (F[k+1])
        J[:, idx[:-1], idx[1:]] = (r_med[1:] * c_der[act, 1:])[:, :-1] / h_r + NU / (2.0 * h_r * E_in[:, :-1])
        # subdiagonal (F[k-1])
        J[:, idx[1:], idx[:-1]] = -(r_med[:-1] * c_izq[act, :-1])[:, 1:] / h_r - NU / (2.0 * h_r * E_in[:, 1:])
        if hay_cr:
            d_tr, d_tt, d_rr, d_rt = (x[act] for x in der)
            # derivadas de eps_theta (puntos medios) respecto a F[k+1] y F[k]
            dm_der = d_tr * 0.5 / r_med + d_tt / h_r
            dm_izq = d_tr * 0.5 / r_med - d_tt / h_r
            J[:, idx, idx] += (r_med[1:] * dm_izq[:, 1:] - r_med[:-1] * dm_der[:, :-1]) / h_r - d_rr / ri
            J[:, idx[:-1], idx[1:]] += (r_med[1:] * dm_der[:, 1:])[:, :-1] / h_r - d_rt[:, :-1] / (2.0 * h_r)
            J[:, idx[1:], idx[:-1]] += -(r_med[:-1] * dm_izq[:, :-1])[:, 1:] / h_r + d_rt[:, 1:] / (2.0 * h_r)
        dF = np.linalg.solve(J, -R[act][..., None])[..., 0]
        # Newton amortiguado: se reduce el paso en las alturas donde el residuo no baja
        paso = np.ones(act.size)
        for _b in range(30):
            F_try = F[act].copy(); F_try[:, 1:-1] += paso[:, None] * dF
            R_try, deps_try, der_try = residuo(F_try, act)
            n_try = np.abs(R_try).max(axis=1)
            merito = np.sqrt((R_try ** 2).sum(axis=1))
            malo = ~((merito < np.sqrt((R[act] ** 2).sum(axis=1))) | (n_try <= tol))
            if not malo.any():
                break
            paso = np.where(malo, 0.5 * paso, paso)
        F[act] = F_try; R[act] = R_try; deps[act] = deps_try; norma[act] = n_try
        if hay_cr:
            for x, x_try in zip(der, der_try):
                x[act] = x_try
    if norma.max() > 1e-7:
        raise RuntimeError(f'La mecánica no convergió (residuo {norma.max():.1e})')

    s_r = np.zeros_like(F); s_r[:, 1:-1] = F[:, 1:-1] / r[1:-1]
    s_th = np.gradient(F, h_r, axis=1, edge_order=2)
    ecr_t_n = np.zeros_like(s_r); ecr_r_n = np.zeros_like(s_r)
    nuevo = None
    if hay_cr:
        sr_nod, st_nod = s_r + sr0_n, s_th + st0_n
        g_rn, g_tn, *_ = _flujo(sr_nod, st_nod, c1_n, c2_n, n_cr)
        sr_m = 0.5 * (F[:, 1:] + F[:, :-1]) / r_med + sr0_m
        sth_m = (F[:, 1:] - F[:, :-1]) / h_r + st0_m
        _, g_tm, *_ = _flujo(sr_m, sth_m, c1_m, c2_m, n_cr)
        seq_n = np.sqrt(sr_nod ** 2 - sr_nod * st_nod + st_nod ** 2)
        nuevo = {'r': estado['r'] + dt_cr * g_rn, 'th': estado['th'] + dt_cr * g_tm,
                 'eq': estado['eq'] + dt_cr * tasa_fluencia(seq_n, Tt, modo_cr), 'z_eq': None}
        ecr_r_n = nuevo['r']
        # fluencia circunferencial en nodos (para el desplazamiento): promedio de los puntos medios
        ecr_t_n[:, 1:-1] = 0.5 * (nuevo['th'][:, 1:] + nuevo['th'][:, :-1])
        ecr_t_n[:, 0] = 1.5 * nuevo['th'][:, 0] - 0.5 * nuevo['th'][:, 1]
        ecr_t_n[:, -1] = 1.5 * nuevo['th'][:, -1] - 0.5 * nuevo['th'][:, -2]
    eps_th_mat = (s_th - NU * s_r) / E_n + eth_n + ecr_t_n   # deformación circunferencial
    u = r * eps_th_mat                                    # desplazamiento radial (m)
    sr_total = -p0 + s_r
    eps_i, _ = _interfaz(sr_total, np.broadcast_to(p0, sr_total.shape))
    eps_r = (s_r - NU * s_th) / E_n + eps_i + eth_n + ecr_r_n
    largo = S + separacion_um(p0 / 1e6) * 1e-6
    eps_abre = np.maximum(sr_total, 0.0) / E_ABIERTO      # parte de apertura franca (vueltas separadas)
    w_r = np.full(nr_, h_r); w_r[0] = w_r[-1] = h_r / 2.0
    return {'F': F, 'ds_r': s_r.T, 's_theta': s_th.T, 'p': np.maximum(-sr_total, 0.0).T,
            'u': u.T, 'eps_r': eps_r.T, 'eps_theta': eps_th_mat.T,
            'separado': (sr_total > 0.0).T, 'extra_b': (eps_abre * largo).T,
            'apertura_mm': (eps_abre * w_r).sum(axis=1) * 1000.0,       # apertura radial total por altura
            'estado': nuevo,
            'creep_eq': (nuevo['eq'] if hay_cr else np.zeros_like(s_r)).T,
            'sigma_eq': np.sqrt((s_r + sr0_n) ** 2 - (s_r + sr0_n) * (s_th + st0_n) + (s_th + st0_n) ** 2).T}

def contacto_inicial():
    p0 = np.repeat(presion_inicial()[:, None], Nz, axis=1)
    return [(np.maximum(p0, P_MIN_ACOPLE), np.zeros((Nr, Nz))) for _ in range(N_BOBINAS)]


# [CAMBIO 9] Horas físicas en las que se guarda un mapa 2D de temperatura (además del instante
# en que se apaga el calentador, que se guarda siempre como "hora_pico_recocido").
HITOS_HORAS = [5, 10, 15, 20, 25, 30]

COLUMNAS_MEC = ['t_h', 'bobina', 'enfriando', 'T_min', 'T_max', 'p_max_MPa', 'dsr_min_MPa', 'dsr_max_MPa',
                's_theta_min_MPa', 's_theta_max_MPa', 'u_interior_mm', 'u_exterior_mm', 'apertura_radial_mm',
                'area_separada_pct', 'p_max_zona_caliente_MPa', 'sigma_eq_max_MPa', 'fluencia_eq_max_pct']

def ejecutar_simulacion_controlada(mat):
    # [CAMBIO 18] El calentador se apaga cuando TODOS los nodos de las 4 bobinas llegaron a T_UMBRAL y
    # además pasaron T_PERMANENCIA_H horas. (Se eliminó el reescalado de la curva de gas del [CAMBIO 10].)
    T_max_gas_loc = T_max_gas

    def obtener_T_gas_loc(t_actual):
        return np.interp(t_actual, t_puntos_seg, T_puntos)

    def tiempo_inicio_enfriamiento(T_gas_ahora):
        """Tiempo de la curva donde el gas ya está en la rama de bajada con valor <= T_gas_ahora.
        Si el gas está en la meseta, es el fin de la meseta (el gas baja de inmediato)."""
        for j in range(idx_fin_meseta, len(t_puntos_seg)):
            if T_puntos[j] <= T_gas_ahora:
                if j == idx_fin_meseta:
                    return t_puntos_seg[j]
                t0, t1 = t_puntos_seg[j - 1], t_puntos_seg[j]
                y0, y1 = T_puntos[j - 1], T_puntos[j]
                return t0 + (T_gas_ahora - y0) * (t1 - t0) / (y1 - y0)
        return t_puntos_seg[-1]

    dt = calcular_dt_estable(mat)
    dt = min(dt, DT_MAX)                     # tope para no perder resolución de los hitos
    T = np.full((N_BOBINAS, Nr, Nz), 25.0)   # [CAMBIO 12] una malla por bobina: T[i] = bobina i+1 (1 = la de abajo)
    pico_nodos = T.copy()
    hist_t = []
    hist_Tgas = []
    hist_cold_spot = []                      # cada elemento: nodo más frío de cada una de las 4 bobinas
    hist_hot_spot = []

    mapas_etapas = {}                        # cada valor: (T[4, Nr, Nz], t_fisico)
    t_llegada_bobinas = np.full(N_BOBINAS, np.nan)   # instante en que TODOS los nodos de cada bobina llegan a T_UMBRAL
    t_umbral = np.nan                        # instante en que llega el último nodo (empieza la permanencia)
    t_sobre_umbral = np.zeros((N_BOBINAS, Nr, Nz))   # s físicos de cada nodo a T >= T_UMBRAL (todo el ciclo)
    hist_ref = []                            # punto de contacto en bobina 1: (media altura, mín. en z, máx. en z)
    # [CAMBIO 20] mecánica y uniformidad
    t_next_mec = 0.0
    F_prev = [None] * N_BOBINAS
    est_cr = [estado_fluencia_inicial() for _ in range(N_BOBINAS)]
    t_mec_ant = 0.0
    contacto = contacto_inicial() if (ACOPLAMIENTO and P0_MODO == 'enrollado') else None
    p0_2d = np.repeat(presion_inicial()[:, None], Nz, axis=1)
    mec_filas = []                # series: (t, bobina) -> indicadores
    p_adh = np.zeros((2, N_BOBINAS, Nr, Nz))        # máx. presión de contacto con T >= T_ADHESION (0 calent., 1 enfr.)
    dp_adh = np.zeros((2, N_BOBINAS, Nr, Nz))       # máx. aumento de presión (p - p0) con T >= T_ADHESION
    dosis_p = np.zeros((N_BOBINAS, Nr, Nz))         # integral p dt con T >= T_ADHESION (MPa h)
    Z_eq = np.zeros((len(T_REF_EQUIV), len(Q_EQUIV), N_BOBINAS, Nr, Nz))   # horas equivalentes
    dT_max = np.zeros((2, N_BOBINAS))               # máx. (Tmax - Tmin) de cada bobina
    r_ref = R_in + DIST_PUNTO_CONTACTO
    i_ref = int(np.searchsorted(r, r_ref)) - 1
    w_ref = (r_ref - r[i_ref]) / dr

    t_virtual_horno = 0.0
    meseta_congelada = False
    desfase_tiempo_acumulado = 0.0
    it = 0
    t_fisico = 0.0
    cold_spot_alcanzado = False
    limite_tiempo_fisico = 35 * 3600
    t_next_hist = 0.0

    # [CAMBIO 13] acumuladores de energía (J). Solo se acumula mientras el calentador está encendido
    # (hasta que la bobina más fría llega al objetivo); después Q < 0 es enfriamiento, no costo de calentar.
    E_caras = np.zeros((N_BOBINAS, 4))        # J por bobina y cara [r_in, r_out, z_inf, z_sup]
    E_inventario = E_perdidas = E_combustible = E_ventilador = 0.0
    T_gas_prev = None
    t_fin_calentamiento = np.nan
    hist_Q_bobinas = []                       # W por bobina (todo el proceso, incluye enfriamiento)
    hist_T_retorno = []
    hist_dT_gas = []

    pbar = tqdm(total=int(limite_tiempo_fisico), unit='s')

    while t_fisico < limite_tiempo_fisico:
        T_viejo = T.copy()
        cold_actual = T_viejo.min(axis=(1, 2))                   # nodo más frío de cada bobina

        t_horas_fisicas = t_fisico / 3600.0
        # [CAMBIO 9] mapas a varios tiempos del proceso
        for hito in HITOS_HORAS:
            clave = f"{hito}h"
            if clave not in mapas_etapas and t_horas_fisicas >= hito:
                mapas_etapas[clave] = (T_viejo.copy(), t_fisico)

        if not cold_spot_alcanzado:
            llegaron = np.isnan(t_llegada_bobinas) & (cold_actual >= T_UMBRAL)
            t_llegada_bobinas[llegaron] = t_fisico
        if np.isnan(t_umbral) and cold_actual.min() >= T_UMBRAL:
            t_umbral = t_fisico

        # [CAMBIO 11] + [CAMBIO 18] Al cumplirse la permanencia: se libera la meseta y el reloj del gas salta
        # al inicio de la bajada, para que el gas empiece a enfriar de inmediato.
        if not cold_spot_alcanzado and not np.isnan(t_umbral) and t_fisico - t_umbral >= T_PERMANENCIA_H * 3600.0 - 1e-6:
            mapas_etapas["hora_pico_recocido"] = (T_viejo.copy(), t_fisico)    # = apagado del calentador
            cold_spot_alcanzado = True
            meseta_congelada = False
            T_gas_ahora = T_max_gas_loc if t_virtual_horno >= t_pico_gas_seg else obtener_T_gas_loc(t_virtual_horno)
            t_virtual_horno = max(t_virtual_horno, tiempo_inicio_enfriamiento(T_gas_ahora))

        if not cold_spot_alcanzado:
            if t_virtual_horno >= t_pico_gas_seg:
                T_gas = T_max_gas_loc
                meseta_congelada = True
            else:
                T_gas = obtener_T_gas_loc(t_virtual_horno)
        else:
            T_gas = obtener_T_gas_loc(t_virtual_horno)

        if not meseta_congelada:
            t_virtual_horno += dt
        else:
            desfase_tiempo_acumulado += dt

        # [CAMBIO 13] calor que el gas entrega a cada cara de cada bobina (mismos h que las condiciones de borde)
        Q_caras = np.array([flujos_calor_bobina(T_viejo[i], T_gas, H_BOBINAS[i]) for i in range(N_BOBINAS)])   # (4, 4) W
        if not cold_spot_alcanzado:                                    # calentador encendido
            dE_inv = V_LIBRE_GAS * rho_gas(T_gas) * cp_gas(T_gas) * (T_gas - T_gas_prev) if T_gas_prev is not None else 0.0
            Q_gas = Q_caras.sum() + dE_inv / dt                        # energía que debe entregarse al gas (W)
            Q_perd = U_PERDIDAS * A_CAMPANA * (T_gas - T_AMBIENTE)     # pérdidas por campana/aislamiento (W)
            E_caras += Q_caras * dt
            E_inventario += dE_inv
            E_perdidas += Q_perd * dt
            E_combustible += max(Q_gas + Q_perd, 0.0) / ETA_CALENTADOR * dt
            E_ventilador += P_VENTILADOR_KW * 1000.0 * dt
        elif np.isnan(t_fin_calentamiento):
            t_fin_calentamiento = t_fisico
        T_gas_prev = T_gas

        if t_fisico >= t_next_hist:
            hist_t.append(t_fisico)
            hist_Tgas.append(T_gas)
            hist_cold_spot.append(cold_actual.copy())
            hist_hot_spot.append(T_viejo.max(axis=(1, 2)))
            perfil_ref = (1.0 - w_ref) * T_viejo[0, i_ref, :] + w_ref * T_viejo[0, i_ref + 1, :]
            hist_ref.append((np.interp(h / 2.0, z, perfil_ref), perfil_ref.min(), perfil_ref.max()))
            hist_Q_bobinas.append(Q_caras.sum(axis=1))
            T_ret, dT_g = cadena_gas(T_gas, Q_caras)
            hist_T_retorno.append(T_ret)
            hist_dT_gas.append(dT_g)
            t_next_hist += 600.0

        # [CAMBIO 20] mecánica cada INTERVALO_MEC_S (y, si hay acoplamiento, actualiza el contacto)
        fase = 1 if cold_spot_alcanzado else 0
        dT_max[fase] = np.maximum(dT_max[fase], T_viejo.max(axis=(1, 2)) - T_viejo.min(axis=(1, 2)))
        if t_fisico >= t_next_mec:
            contacto_nuevo = []
            for i in range(N_BOBINAS):
                res_m = resolver_esfuerzos(T_viejo[i], F_prev[i], estado=est_cr[i], dt_cr=t_fisico - t_mec_ant)
                F_prev[i] = res_m['F']
                if res_m['estado'] is not None:
                    est_cr[i] = res_m['estado']
                caliente = T_viejo[i] >= T_ADHESION
                p_adh[fase, i] = np.where(caliente, np.maximum(p_adh[fase, i], res_m['p']), p_adh[fase, i])
                dp_adh[fase, i] = np.where(caliente, np.maximum(dp_adh[fase, i], res_m['p'] - p0_2d), dp_adh[fase, i])
                dosis_p[i] += np.where(caliente, res_m['p'] / 1e6, 0.0) * INTERVALO_MEC_S / 3600.0
                mec_filas.append((t_fisico / 3600.0, i + 1, fase, T_viejo[i].min(), T_viejo[i].max(),
                                  res_m['p'].max() / 1e6, res_m['ds_r'].min() / 1e6, res_m['ds_r'].max() / 1e6,
                                  res_m['s_theta'].min() / 1e6, res_m['s_theta'].max() / 1e6,
                                  res_m['u'][0].mean() * 1000.0, res_m['u'][-1].mean() * 1000.0,
                                  res_m['apertura_mm'].max(), 100.0 * np.average(res_m['separado'], weights=V_CELDA),
                                  res_m['p'][caliente].max() / 1e6 if caliente.any() else np.nan,
                                  res_m['sigma_eq'].max() / 1e6, 100.0 * res_m['creep_eq'].max()))
                if ACOPLAMIENTO:
                    contacto_nuevo.append((np.maximum(res_m['p'], P_MIN_ACOPLE), res_m['extra_b']))
            if ACOPLAMIENTO:
                contacto = contacto_nuevo
            t_next_mec += INTERVALO_MEC_S
            t_mec_ant = t_fisico

        # [CAMBIO 12] cada bobina avanza con su propia convección (mismo gas para todas)
        for i in range(N_BOBINAS):
            T[i] = paso_bobina(T_viejo[i], T_gas, H_BOBINAS[i], mat, dt, None if contacto is None else contacto[i])
        t_sobre_umbral += dt * (T >= T_UMBRAL)
        np.maximum(pico_nodos, T, out=pico_nodos)
        inv_T = 1.0 / (T + 273.15)
        for a_i, T_ref in enumerate(T_REF_EQUIV):
            for q_i, Q_act in enumerate(Q_EQUIV):
                Z_eq[a_i, q_i] += dt / 3600.0 * np.exp(-Q_act / 8.314 * (inv_T - 1.0 / (T_ref + 273.15)))

        if t_virtual_horno >= t_puntos_seg[-1]:
            break

        t_fisico += dt
        it += 1
        if it % 500 == 0:
            pbar.update(int(500 * dt))

    pbar.close()

    # [CAMBIO 13] verificación: la energía entregada por el gas debe ser la que ganó el acero
    T_fin_cal = mapas_etapas["hora_pico_recocido"][0] if "hora_pico_recocido" in mapas_etapas else T
    E_acero = sum(energia_acero_J(T_fin_cal[i], mat) for i in range(N_BOBINAS))
    energia = {
        't_fin_calentamiento': t_fin_calentamiento,
        'E_caras': E_caras, 'E_bobinas': float(E_caras.sum()), 'E_inventario': E_inventario,
        'E_perdidas': E_perdidas, 'E_combustible': E_combustible, 'E_ventilador': E_ventilador,
        'E_acero': E_acero, 'masa_acero': N_BOBINAS * masa_bobina_kg(mat),
        'hist_Q_bobinas': np.array(hist_Q_bobinas), 'hist_T_retorno': np.array(hist_T_retorno),
        'hist_dT_gas': np.array(hist_dT_gas),
        't_umbral': t_umbral, 't_sobre_min_h': float(t_sobre_umbral.min()) / 3600.0,
        'hist_ref': np.array(hist_ref), 'hot_max': float(np.max(hist_hot_spot)),
        'mec': pd.DataFrame(mec_filas, columns=COLUMNAS_MEC), 'p_adh': p_adh, 'dp_adh': dp_adh, 'dosis_p': dosis_p,
        'Z_eq': Z_eq, 'dT_max': dT_max, 't_sobre_h': t_sobre_umbral / 3600.0,
        'pico': pico_nodos, 't_bobinas_h': t_llegada_bobinas / 3600.0,
    }
    return (np.array(hist_t), hist_Tgas, np.array(hist_cold_spot), np.array(hist_hot_spot), T,
            desfase_tiempo_acumulado, mapas_etapas, t_llegada_bobinas, energia)

print("Ejecutando simulación controlada dinámicamente (4 bobinas, SAE 1010)...")
t_1010, Tgas_1010, cold_1010, hot_1010, T_final_1010, desfase_1010, mapas_1010, llegada_1010, energia_1010 = ejecutar_simulacion_controlada(ACERO_1010)

print("Ejecutando simulación controlada dinámicamente (4 bobinas, SAE 1006)...")
t_1006, Tgas_1006, cold_1006, hot_1006, T_final_1006, desfase_1006, mapas_1006, llegada_1006, energia_1006 = ejecutar_simulacion_controlada(ACERO_1006)

# -- Gráfica 1: gas y cold spot de cada una de las 4 bobinas --
fig1, axs1 = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
for ax, titulo_dif, t_x, Tg_x, cold_x in ((axs1[0], 'SAE 1010', t_1010, Tgas_1010, cold_1010),
                                          (axs1[1], 'SAE 1006', t_1006, Tgas_1006, cold_1006)):
    ax.plot(t_x / 3600.0, Tg_x, label='Gas del horno (control)', color='orange', linestyle='--', linewidth=2)
    for i in range(N_BOBINAS):
        ax.plot(t_x / 3600.0, cold_x[:, i], label=f'Nodo más frío - Bobina {i + 1}', color=f'C{i}', linewidth=2)
    ax.axhline(T_UMBRAL, color='purple', linestyle='-.', alpha=0.8, label=f'Umbral adoptado ({T_UMBRAL:.0f} °C, {T_PERMANENCIA_H:g} h)')
    ax.set_title(titulo_dif, fontsize=13, fontweight='bold')
    ax.set_xlabel('Tiempo Físico Transcurrido (horas)', fontsize=11)
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
axs1[0].set_ylabel('Temperatura (°C)', fontsize=11)
axs1[0].legend(fontsize=9, loc='lower right')
fig1.suptitle('Simulación Dinámica: 4 bobinas apiladas (Bobina 1 = la de abajo)', fontsize=14, fontweight='bold')
fig1.tight_layout()
plt.show()

# -- Gráfica 2: mapas de calor 2D del proceso de recocido, 4 bobinas apiladas (estilo paper) --
def graficar_mapas_calor_bobina(mapas, r, z, titulo=None, nombre_archivo=None,
                                espejar=True, suavizado='bicubic', max_paneles=6,
                                span_min=300.0, t_rojo=T_UMBRAL, frac_rojo=0.8, gap_z=0.12):
    """
    Mapas de calor 2D de las 4 bobinas apiladas a distintos tiempos del recocido (cronológico).
      - colormap 'jet' suavizado, sin ejes; bobina 1 abajo y bobina 4 arriba (separadas por `gap_z`)
      - corte espejado respecto al eje (se ve cada bobina completa)
      - escala dinámica por panel con ancho mínimo `span_min` (°C): mucho contraste mientras hay
        gradientes grandes, y colores casi iguales cuando las bobinas están a temperatura uniforme
      - zona de recocido anclada: desde `t_rojo` (el umbral) hacia arriba los colores son naranja/rojo
        (`frac_rojo` = posición de t_rojo en la escala, 0.8 = naranja-rojo en 'jet')
      - una barra de color por panel (común a las 4 bobinas), números en negrita Times
      - bajo cada panel: tiempo físico; el panel del apagado del calentador va resaltado

    mapas : dict {etapa: (T[N_BOBINAS, Nr, Nz], t_fisico_seg)}, tal como lo devuelve la simulación
    """
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'Liberation Serif', 'DejaVu Serif'],
        'font.weight': 'bold',
        'mathtext.fontset': 'stix',
    })

    items = sorted(mapas.items(), key=lambda kv: kv[1][1])          # orden cronológico
    # si hay más paneles de los deseados, se descartan hitos (nunca el del apagado)
    while len(items) > max_paneles:
        idx = next(i for i, (k, _) in enumerate(items) if k != "hora_pico_recocido")
        items.pop(idx)
    n = len(items)
    if n == 0:
        print("No hay mapas guardados para graficar.")
        return None

    n_bob = items[0][1][0].shape[0]
    alto_total = n_bob * z[-1] + (n_bob - 1) * gap_z
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 8.0), constrained_layout=True)
    axes = np.atleast_1d(axes)

    for i, (ax, (clave, (T4, t_seg))) in enumerate(zip(axes, items)):
        es_pico = (clave == "hora_pico_recocido")

        # Escala DINÁMICA por panel (misma para las 4 bobinas del panel)
        tmin, tmax = float(T4.min()), float(T4.max())
        if tmax >= t_rojo - 50.0:
            # Zona caliente / de recocido: el tope de la escala se ancla para que `t_rojo` (el umbral)
            # caiga en naranja-rojo y todo lo que esté por encima sea rojo.
            tope_fijo = t_rojo + (1.0 - frac_rojo) * span_min
            tmax = max(tope_fijo, tmax)
            tmin = min(tmax - span_min, tmin)
        elif tmax - tmin < span_min:
            centro = 0.5 * (tmin + tmax)
            tmin, tmax = centro - span_min / 2.0, centro + span_min / 2.0

        for k in range(n_bob):
            M = T4[k].T                                  # (Nz, Nr): filas = z, columnas = r
            if espejar:
                M = np.hstack([M[:, ::-1], M])           # [r_out..r_in | r_in..r_out]
                x0, x1 = -r[-1], r[-1]
            else:
                x0, x1 = r[0], r[-1]
            zb = k * (z[-1] + gap_z)
            im = ax.imshow(M, origin='lower', cmap='jet', vmin=tmin, vmax=tmax,
                           aspect='auto', interpolation=suavizado, extent=[x0, x1, zb, zb + z[-1]])
        ax.set_xlim(x0, x1)
        ax.set_ylim(0, alto_total)

        ax.set_xticks([])
        if i == 0:      # numeración de bobinas solo en el primer panel
            ax.set_yticks([k * (z[-1] + gap_z) + z[-1] / 2.0 for k in range(n_bob)])
            ax.set_yticklabels([f"{k + 1}" for k in range(n_bob)], fontsize=12, fontweight='bold')
            ax.tick_params(axis='y', length=0)
            ax.set_ylabel('Bobina', fontsize=12, fontweight='bold')
        else:
            ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(es_pico)
            if es_pico:
                s.set_edgecolor('black')
                s.set_linewidth(3)

        ax.text(0.0, 1.01, f"({chr(97 + i)})", transform=ax.transAxes,
                fontsize=13, fontweight='bold', va='bottom', ha='left')

        etiqueta = f"t = {t_seg / 3600.0:.1f} h"
        if es_pico:
            etiqueta += f"\nFin de {T_PERMANENCIA_H:g} h a {T_UMBRAL:.0f} °C"
        ax.set_xlabel(etiqueta, fontsize=12, fontweight='bold', labelpad=8)

        cb = fig.colorbar(im, ax=ax, fraction=0.07, pad=0.04, aspect=35)
        cb.ax.tick_params(labelsize=11, width=1.2, length=4)
        for lab in cb.ax.get_yticklabels():
            lab.set_fontweight('bold')
            lab.set_fontfamily('serif')
        cb.outline.set_linewidth(1.2)

    if titulo:
        fig.suptitle(titulo, fontsize=14, fontweight='bold')
    if nombre_archivo:
        fig.savefig(nombre_archivo, dpi=250, bbox_inches='tight')
    plt.show()
    return fig

graficar_mapas_calor_bobina(mapas_1010, r, z,
                            titulo="Proceso de recocido, 4 bobinas - SAE 1010",
                            nombre_archivo='mapas_calor_SAE_1010.png')
graficar_mapas_calor_bobina(mapas_1006, r, z,
                            titulo="Proceso de recocido, 4 bobinas - SAE 1006",
                            nombre_archivo='mapas_calor_SAE_1006.png')

# -- Resultados del caso (umbral y permanencia del bloque CASO DE REFERENCIA) --
TEMPS_OBJETIVO = [T_UMBRAL]

def tiempo_objetivo_h(mapas):
    """Hora física (h) de apagado del calentador (umbral + permanencia); NaN si no se alcanzó."""
    return mapas["hora_pico_recocido"][1] / 3600.0 if "hora_pico_recocido" in mapas else np.nan

# resultados_obj[acero][umbral] = (t, Tgas, nodo_mas_frio[n, 4], desfase, t_llegada_por_bobina[4])
resultados_obj = {'1010': {T_UMBRAL: (t_1010, Tgas_1010, cold_1010, desfase_1010, llegada_1010)},
                  '1006': {T_UMBRAL: (t_1006, Tgas_1006, cold_1006, desfase_1006, llegada_1006)}}
tiempos_obj = {'1010': {T_UMBRAL: tiempo_objetivo_h(mapas_1010)},
               '1006': {T_UMBRAL: tiempo_objetivo_h(mapas_1006)}}
energia_obj = {'1010': {T_UMBRAL: energia_1010}, '1006': {T_UMBRAL: energia_1006}}      # [CAMBIO 13]


# -- Tabla de resultados: tiempo en que el recocido llega a cada temperatura objetivo --
# El tiempo es el de la bobina MÁS FRÍA (la que limita el proceso). La bobina limitante es la última en llegar.
filas = []
filas_bobinas = []
for T_obj in TEMPS_OBJETIVO:
    tA = tiempos_obj['1010'][T_obj]
    tB = tiempos_obj['1006'][T_obj]
    llA = resultados_obj['1010'][T_obj][4] / 3600.0
    llB = resultados_obj['1006'][T_obj][4] / 3600.0
    limA = int(np.nanargmax(llA)) + 1 if not np.all(np.isnan(llA)) else np.nan
    limB = int(np.nanargmax(llB)) + 1 if not np.all(np.isnan(llB)) else np.nan
    filas.append({
        'Umbral (°C)': int(T_obj),
        'Tiempo SAE 1010 (h)': round(tA, 2),
        'Tiempo SAE 1006 (h)': round(tB, 2),
        'Diferencia 1010 - 1006 (h)': round(tA - tB, 2),
        'Diferencia (%)': round(100.0 * (tA - tB) / tB, 1) if tB else np.nan,
        'Bobina limitante 1010': limA,
        'Bobina limitante 1006': limB,
        'Último nodo llega al umbral 1010 (h)': round(energia_obj['1010'][T_obj]['t_umbral'] / 3600.0, 2),
        'Último nodo llega al umbral 1006 (h)': round(energia_obj['1006'][T_obj]['t_umbral'] / 3600.0, 2),
        'Mín. tiempo de un nodo sobre umbral 1010 (h)': round(energia_obj['1010'][T_obj]['t_sobre_min_h'], 2),
        'Mín. tiempo de un nodo sobre umbral 1006 (h)': round(energia_obj['1006'][T_obj]['t_sobre_min_h'], 2),
        'Meseta extra 1010 (h)': round(resultados_obj['1010'][T_obj][3] / 3600.0, 2),
        'Meseta extra 1006 (h)': round(resultados_obj['1006'][T_obj][3] / 3600.0, 2),
    })
    for nombre, ll in (('SAE 1010', llA), ('SAE 1006', llB)):
        fila_b = {'Umbral (°C)': int(T_obj), 'Acero': nombre}
        for i in range(N_BOBINAS):
            fila_b[f'Bobina {i + 1} (h)'] = round(ll[i], 2)
        filas_bobinas.append(fila_b)

df_resultados = pd.DataFrame(filas)
df_bobinas = pd.DataFrame(filas_bobinas)
print("\nTabla de resultados (tiempos = apagado del calentador; NaN = no se alcanzó):")
print(df_resultados.to_string(index=False))
print("\nHora en que TODOS los nodos de cada bobina alcanzan el umbral:")
print(df_bobinas.to_string(index=False))
df_resultados.to_csv('tabla_resultados_recocido.csv', index=False)
df_bobinas.to_csv('tabla_resultados_por_bobina.csv', index=False)

fig_tab, ax_tab = plt.subplots(figsize=(15, 1.0 + 0.55 * len(df_resultados)))
ax_tab.axis('off')
tabla = ax_tab.table(cellText=df_resultados.values, colLabels=df_resultados.columns,
                     cellLoc='center', loc='center')
tabla.auto_set_font_size(False)
tabla.set_fontsize(10)
tabla.scale(1, 1.8)
for (fila, col), celda in tabla.get_celld().items():
    if fila == 0:
        celda.set_text_props(fontweight='bold', color='white')
        celda.set_facecolor('#404040')
ax_tab.set_title('Resultados del caso de referencia (4 bobinas)',
                 fontsize=13, fontweight='bold')
fig_tab.savefig('tabla_resultados_recocido.png', dpi=200, bbox_inches='tight')
plt.show()

# -- Tabla de energía: costo energético de calentar el gas protector (hasta que el calentador se apaga) --
J_A_KWH = 1.0 / 3.6e6
filas_e = []
for T_obj in TEMPS_OBJETIVO:
    for etiqueta_dif, nombre in (('1010', 'SAE 1010'), ('1006', 'SAE 1006')):
        e = energia_obj[etiqueta_dif][T_obj]
        E_bob = e['E_bobinas'] * J_A_KWH                          # energía que el gas entrega a las 4 bobinas
        E_gas = (e['E_bobinas'] + e['E_inventario']) * J_A_KWH    # + inventario de gas (rho*V*cp*dT)
        E_perd = e['E_perdidas'] * J_A_KWH
        E_comb = e['E_combustible'] * J_A_KWH                     # (E_gas + pérdidas) / eficiencia del calentador
        E_vent = e['E_ventilador'] * J_A_KWH
        t_ton = e['masa_acero'] / 1000.0
        fila_e = {
            'Umbral (°C)': int(T_obj), 'Acero': nombre,
            'Fin calentamiento (h)': round(e['t_fin_calentamiento'] / 3600.0, 2),
            'E. a bobinas (kWh)': round(E_bob),
            'E. inventario gas (kWh)': round(e['E_inventario'] * J_A_KWH, 2),
            'Pérdidas campana (kWh)': round(E_perd),
            'E. combustible (kWh)': round(E_comb),
            'E. ventilador (kWh)': round(E_vent),
            'kWh comb./t acero': round(E_comb / t_ton, 1),
            'Costo (USD)': round(E_comb * PRECIO_COMBUSTIBLE_USD_KWH + E_vent * PRECIO_ELECTRICIDAD_USD_KWH),
            'Máx. caída T gas (°C)': round(float(np.max(e['hist_dT_gas'])), 1),
            'Balance gas vs acero (%)': round(100.0 * (e['E_bobinas'] - e['E_acero']) / e['E_acero'], 2),
        }
        for i in range(N_BOBINAS):
            fila_e[f'E. bobina {i + 1} (kWh)'] = round(e['E_caras'][i].sum() * J_A_KWH)
        filas_e.append(fila_e)
df_energia = pd.DataFrame(filas_e)
print("\nCosto energético del calentamiento (supuestos editables al inicio: ETA_CALENTADOR, U_PERDIDAS, P_VENTILADOR_KW, precios):")
print(df_energia.T.to_string(header=False))
df_energia.to_csv('tabla_energia_recocido.csv', index=False)

# -- Gráfica 4: potencia que entrega el gas a cada bobina (kW) y caída de T del gas a lo largo del circuito --
fig4, axs4 = plt.subplots(2, 2, figsize=(16, 9), sharex='col')
for col, (etiqueta_dif, titulo_dif, t_x) in enumerate((('1010', 'SAE 1010', t_1010), ('1006', 'SAE 1006', t_1006))):
    e = energia_obj[etiqueta_dif][T_UMBRAL]
    n_h = len(e['hist_Q_bobinas'])
    for i in range(N_BOBINAS):
        axs4[0, col].plot(t_x[:n_h] / 3600.0, e['hist_Q_bobinas'][:, i] / 1000.0, color=f'C{i}', linewidth=2, label=f'Bobina {i + 1}')
    axs4[0, col].axhline(0, color='k', linewidth=0.8)
    axs4[0, col].axvline(e['t_fin_calentamiento'] / 3600.0, color='gray', linestyle='--', label='Fin del calentamiento')
    axs4[0, col].set_title(f'{titulo_dif} - calor del gas hacia cada bobina', fontsize=12, fontweight='bold')
    axs4[0, col].grid(True, linestyle='--', alpha=0.5)
    axs4[1, col].plot(t_x[:n_h] / 3600.0, e['hist_dT_gas'], color='crimson', linewidth=2)
    axs4[1, col].set_title('Caída máxima de T del gas a lo largo del circuito (chequeo de T uniforme)', fontsize=11)
    axs4[1, col].set_xlabel('Tiempo Físico Transcurrido (horas)', fontsize=11)
    axs4[1, col].grid(True, linestyle='--', alpha=0.5)
axs4[0, 0].set_ylabel('Potencia (kW)', fontsize=11)
axs4[1, 0].set_ylabel('ΔT gas (°C)', fontsize=11)
axs4[0, 0].legend(fontsize=9, loc='upper right')
fig4.suptitle(f'Balance de energía del gas protector (objetivo {T_UMBRAL:.0f} °C)', fontsize=14, fontweight='bold')
fig4.tight_layout()
fig4.savefig('energia_gas_bobinas.png', dpi=200, bbox_inches='tight')
plt.show()

# -- Gráfica 5: punto de comparación con la temperatura de contacto de Ternium --
fig5, axs5 = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
for ax, nombre, t_x, Tg_x, e in ((axs5[0], 'SAE 1010', t_1010, Tgas_1010, energia_1010), (axs5[1], 'SAE 1006', t_1006, Tgas_1006, energia_1006)):
    ax.plot(t_x / 3600.0, Tg_x, color='orange', linestyle='--', label='Gas')
    ax.fill_between(t_x / 3600.0, e['hist_ref'][:, 1], e['hist_ref'][:, 2], alpha=0.25, color='C0', label='Rango en la altura')
    ax.plot(t_x / 3600.0, e['hist_ref'][:, 0], color='C0', label='Media altura')
    ax.axhline(635.0, color='crimson', linestyle=':', label='Contacto Ternium (635 °C)')
    ax.axvline(e['t_fin_calentamiento'] / 3600.0, color='gray', linestyle='--', label='Apagado')
    ax.set_title(f'{nombre} - bobina 1, {DIST_PUNTO_CONTACTO * 1000:.0f} mm radiales desde el interior', fontweight='bold')
    ax.set_xlabel('Tiempo (h)'); ax.grid(alpha=0.4)
axs5[0].set_ylabel('T (°C)'); axs5[0].legend(fontsize=8, loc='lower right')
fig5.tight_layout()
fig5.savefig('punto_contacto_25in.png', dpi=180, bbox_inches='tight')
plt.show()

# =============================================================================
# [CAMBIO 20] REPORTE DE DEFORMACIONES, PEGADO Y UNIFORMIDAD
# =============================================================================
filas_peg, filas_def, filas_uni, filas_z = [], [], [], []
for nombre, e in (('SAE 1010', energia_1010), ('SAE 1006', energia_1006)):
    d = e['mec']
    for i in range(N_BOBINAS):
        di = d[d['bobina'] == i + 1]
        filas_def.append({'Acero': nombre, 'Bobina': i + 1,
                          'u interior mín/máx (mm)': f"{di['u_interior_mm'].min():.2f} / {di['u_interior_mm'].max():.2f}",
                          'u exterior mín/máx (mm)': f"{di['u_exterior_mm'].min():.2f} / {di['u_exterior_mm'].max():.2f}",
                          'Cambio sigma_r mín/máx (MPa)': f"{di['dsr_min_MPa'].min():.2f} / {di['dsr_max_MPa'].max():.2f}",
                          'sigma_theta mín/máx (MPa)': f"{di['s_theta_min_MPa'].min():.1f} / {di['s_theta_max_MPa'].max():.1f}",
                          'Apertura radial máx (mm)': round(di['apertura_radial_mm'].max(), 3),
                          'Área separada máx (%)': round(di['area_separada_pct'].max(), 1),
                          'sigma_eq máx (MPa)': round(di['sigma_eq_max_MPa'].max(), 1),
                          'Fluencia equivalente acumulada máx (%)': round(di['fluencia_eq_max_pct'].max(), 4),
                          'u exterior al final de la simulación (mm)': round(di['u_exterior_mm'].iloc[-1], 2),
                          'sigma_eq al final (MPa)': round(di['sigma_eq_max_MPa'].iloc[-1], 1)})
        fila = {'Acero': nombre, 'Bobina': i + 1}
        for f_i, fase_n in enumerate(('calentamiento', 'enfriamiento')):
            fila[f'p máx con T>={T_ADHESION:.0f} - {fase_n} (MPa)'] = round(e['p_adh'][f_i, i].max() / 1e6, 2)
            fila[f'aumento máx de p - {fase_n} (MPa)'] = round(e['dp_adh'][f_i, i].max() / 1e6, 2)
        p_peor = e['p_adh'][:, i].max()
        fila['Dosis presión-tiempo máx (MPa h)'] = round(e['dosis_p'][i].max(), 1)
        fila['sigma* para xi <= -0.10 (MPa)'] = round(p_peor / 0.90 / 1e6, 2)     # xi = (p - s*)/s*
        if SIGMA_CRITICA:
            fila['xi'] = round((p_peor - SIGMA_CRITICA) / SIGMA_CRITICA, 3)
        filas_peg.append(fila)
        pico_i = e['pico'][i]
        filas_uni.append({'Acero': nombre, 'Bobina': i + 1,
                          'dT máx calentamiento (°C)': round(e['dT_max'][0, i], 1),
                          'dT máx enfriamiento (°C)': round(e['dT_max'][1, i], 1),
                          'Pico mín (°C)': round(pico_i.min(), 1), 'Pico máx (°C)': round(pico_i.max(), 1),
                          'Dispersión de picos (°C)': round(pico_i.max() - pico_i.min(), 1),
                          'Toda la bobina en el umbral (h)': round(e['t_bobinas_h'][i], 2),
                          'Tiempo sobre umbral mín (h)': round(e['t_sobre_h'][i].min(), 2),
                          'Tiempo sobre umbral máx (h)': round(e['t_sobre_h'][i].max(), 2)})
        for a_i, T_ref in enumerate(T_REF_EQUIV):
            for q_i, Q_act in enumerate(Q_EQUIV):
                Zi = e['Z_eq'][a_i, q_i, i]
                filas_z.append({'Acero': nombre, 'Bobina': i + 1, 'T ref (°C)': T_ref, 'Q (kJ/mol)': Q_act / 1000.0,
                                'Z mín (h)': round(Zi.min(), 3), 'Z máx (h)': round(Zi.max(), 3),
                                'Zmáx/Zmín': round(Zi.max() / Zi.min(), 2), 'Todos los nodos Z>=1': bool(Zi.min() >= 1.0),
                                'Nodos con Z>=1 (% vol.)': round(100.0 * np.average(Zi >= 1.0, weights=V_CELDA), 1)})
df_def, df_peg, df_uni, df_z = (pd.DataFrame(x) for x in (filas_def, filas_peg, filas_uni, filas_z))
etiqueta_mec = (f"contacto={PARAMETROS_CONTACTO} | E={E_MODO} | p0={P0_MODO} | acoplado={ACOPLAMIENTO} | fluencia={CREEP_MODO}")
for titulo_t, df_t, archivo in (('Deformaciones y esfuerzos', df_def, 'tabla_deformaciones.csv'),
                                ('Pegado (indicadores)', df_peg, 'tabla_pegado.csv'),
                                ('Uniformidad térmica', df_uni, 'tabla_uniformidad.csv'),
                                ('Uniformidad por horas equivalentes', df_z, 'tabla_horas_equivalentes.csv')):
    print(f"\n{titulo_t}  [{etiqueta_mec}]")
    print(df_t.to_string(index=False))
    df_t.to_csv(archivo, index=False)
if SIGMA_CRITICA is None:
    print("\nxi (índice de pegado) NO se calcula: falta la presión crítica sigma* (definir SIGMA_CRITICA_MPA).")
pd.concat([energia_1010['mec'].assign(acero='SAE 1010'), energia_1006['mec'].assign(acero='SAE 1006')]).to_csv('historia_mecanica.csv', index=False)

# -- Gráfica 6: indicadores mecánicos en el tiempo --
fig6, axs6 = plt.subplots(4, 2, figsize=(16, 15), sharex='col')
paneles = (('p_max_zona_caliente_MPa', f'Presión máx. donde T >= {T_ADHESION:.0f} °C (MPa)'),
           ('apertura_radial_mm', 'Apertura radial máx. (mm)'), ('u_exterior_mm', 'Desplazamiento radio exterior (mm)'), (None, 'Tmax - Tmin por bobina (°C)'))
for col, (nombre, e) in enumerate((('SAE 1010', energia_1010), ('SAE 1006', energia_1006))):
    d = e['mec']
    for fila_i, (campo, titulo_p) in enumerate(paneles):
        ax = axs6[fila_i, col]
        for i in range(N_BOBINAS):
            di = d[d['bobina'] == i + 1]
            ax.plot(di['t_h'], di[campo] if campo else di['T_max'] - di['T_min'], color=f'C{i}', label=f'Bobina {i + 1}')
        ax.axvline(e['t_fin_calentamiento'] / 3600.0, color='gray', linestyle='--')
        ax.set_title(f'{nombre} - {titulo_p}', fontsize=10, fontweight='bold'); ax.grid(alpha=0.4)
    axs6[3, col].set_xlabel('Tiempo (h)')
axs6[0, 0].legend(fontsize=8)
fig6.suptitle(etiqueta_mec, fontsize=11)
fig6.tight_layout()
fig6.savefig('indicadores_mecanicos.png', dpi=170, bbox_inches='tight')
plt.show()

# -- Gráfica 7: mapas por bobina (SAE 1006 y 1010): presión en zona caliente y horas equivalentes --
fig7, axs7 = plt.subplots(4, 4, figsize=(15, 12), constrained_layout=True)
campos = []
for nombre, e in (('1010', energia_1010), ('1006', energia_1006)):
    campos.append((f'{nombre}: p máx caliente (MPa)', e['p_adh'].max(axis=0) / 1e6))
    campos.append((f'{nombre}: Z a 600 °C, Q=336 (h)', e['Z_eq'][0, 1]))
for fila_i, (titulo_m, campo4) in enumerate(campos):
    vmin, vmax = float(campo4.min()), float(campo4.max())
    for i in range(N_BOBINAS):
        ax = axs7[fila_i, i]
        im = ax.pcolormesh(r * 1000, z * 1000, campo4[i].T, cmap='jet', vmin=vmin, vmax=max(vmax, vmin + 1e-9), shading='gouraud')
        ax.set_title(f'{titulo_m} - bobina {i + 1}', fontsize=9, fontweight='bold')
        ax.set_xlabel('r (mm)', fontsize=8); ax.set_ylabel('z (mm)', fontsize=8)
    fig7.colorbar(im, ax=axs7[fila_i, :], fraction=0.02)
fig7.savefig('mapas_pegado_uniformidad.png', dpi=170, bbox_inches='tight')
plt.show()

print(f"La meseta de recocido se extendió por {desfase_1010/3600.0:.2f} horas para SAE 1010 antes del enfriamiento.")
print(f"La meseta de recocido se extendió por {desfase_1006/3600.0:.2f} horas para SAE 1006 antes del enfriamiento.")


# =============================================================================
# [CAMBIO 14] OPTIMIZACIÓN DEL PERFIL DEL GAS MEDIANTE RECOCIDO SIMULADO
# =============================================================================
# Cada candidato es un PERFIL COMPLETO: se simula todo el ciclo y entonces se aplica Metrópolis.
# Variables (9): 8 temperaturas intermedias del gas y la temperatura de meseta (<= T_MESETA_GAS). El apagado ya
# no es variable: lo fija el criterio del caso (todos los nodos a T_UMBRAL + T_PERMANENCIA_H).
# Requiere numba (incluido en Google Colab): el evaluador compilado usa las MISMAS ecuaciones que
# paso_bobina / flujos_calor_bobina y es lo que hace viable correr miles de ciclos.

EJECUTAR_OPTIMIZACION = os.environ.get('EJECUTAR_OPTIMIZACION', '1') == '1'

# ---- Parámetros editables de la optimización ----
SA_ITERACIONES = int(os.environ.get('SA_ITERACIONES', 3000))   # perfiles evaluados por acero y por semilla
SA_SEMILLAS = [int(s) for s in os.environ.get('SA_SEMILLAS', '1,2').split(',')]
KAPPA = float(os.environ.get('KAPPA', 1.0))   # 1.0 = no exigir al acero más que el benchmark; 1.1 = 10 % de holgura
C_HORA_USD = 0.0                              # valor de una hora de horno (USD/h)

# Nodos del perfil: son horas del CSV corregido; el arranque (hasta 0.97 h) se deja igual al benchmark
HORA_FIN_ARRANQUE = 0.97
HORAS_NODOS = np.array([1.51, 2.89, 3.77, 5.63, 6.75, 7.87, 8.55, 9.87])
HORA_INICIO_MESETA = 12.15
NOMBRES_VAR = [f"T gas {t:.2f} h" for t in HORAS_NODOS] + ["T meseta"]

# Esquema de Metrópolis
# J está normalizado con el costo del benchmark (J = 0.01 equivale a 1 % del costo), así que tau se define
# con empeoramientos interpretables: tau = -DJ / ln(probabilidad de aceptarlo)
DJ_INICIAL = 0.02            # al inicio, un empeoramiento de 2 % ...
P_ACEPTA_INICIAL = 0.60      # ... se acepta con 60 % de probabilidad
DJ_FINAL = 0.001             # al final, un empeoramiento de 0.1 % del costo ...
P_ACEPTA_FINAL = 0.01        # ... se acepta solo con 1 % de probabilidad
MU_INICIAL, MU_FINAL = 0.005, 0.5       # peso de las penalizaciones (crece)
AMP_B_INICIAL, AMP_B_FINAL = 0.10, 0.01 # b ~ U(1-amp, 1+amp): empieza en 0.9-1.1 y se estrecha
                                        # (poner AMP_B_FINAL = 0.10 para mantener 0.9-1.1 fijo)

# Límites: intervalos de temperatura y tolerancias numéricas
ANCHO_BIN = 25.0
BORDES_BIN = np.arange(0.0, 825.0 + ANCHO_BIN, ANCHO_BIN)
TOL = {'frio': 0.05, 'dT': 0.5, 'rampa': 0.5, 'uniformidad': 0.5, 'caliente': 0.2, 'potencia': 0.005}
ESCALA = {'frio': 1.0, 'dT': 2.0, 'rampa': 2.0, 'uniformidad': 1.0, 'caliente': 1.0, 'potencia': 0.02}


if EJECUTAR_OPTIMIZACION and ACOPLAMIENTO:
    print("\nOptimización omitida: el evaluador compilado usa contacto fijo (correr con ACOPLAMIENTO=0).")
elif EJECUTAR_OPTIMIZACION:
    from numba import njit

    @njit(cache=False)
    def _interp_uniforme(x, x0, paso, tabla):
        """Interpolación lineal en una tabla de paso constante, saturando en los extremos (igual que np.interp)."""
        s = (x - x0) / paso
        if s <= 0.0:
            return tabla[0]
        n = tabla.shape[0]
        if s >= n - 1:
            return tabla[n - 1]
        k = int(s)
        return tabla[k] + (s - k) * (tabla[k + 1] - tabla[k])

    @njit(cache=False)
    def _paso_nb(T, Tn, Tg, H, dt, lam_ref, ev_tab, lg_tab, r, dr, k_fis, A_z, alto, g_r_geo, g_z_geo, lr, lz, Q):
        """Un paso explícito de UNA bobina (mismas ecuaciones que paso_bobina). Escribe el resultado en Tn."""
        S_, b_, eps_, psi_, sig_, sigp_, m_ = k_fis[0], k_fis[1], k_fis[2], k_fis[3], k_fis[4], k_fis[5], k_fis[6]
        nr, nz = T.shape
        cte_rd = sigp_ * psi_ ** -0.94 / (1.13 * m_)
        cte_rr = (2.0 - eps_) / (4.0 * (1.0 - psi_) * eps_ * sig_)
        for i in range(nr):
            for j in range(nz):
                t = T[i, j]
                l_z = _interp_uniforme(t, 0.0, 100.0, lam_ref)
                tk = t + 273.15
                inv = tk * tk * tk / cte_rr + (1.0 - psi_) * _interp_uniforme(t, 0.0, 5.0, lg_tab) / b_ + l_z / cte_rd
                r_tot = S_ / l_z + 1.0 / inv
                lr[i, j] = (S_ + b_) / r_tot
                lz[i, j] = l_z
                Q[i, j] = 0.0
        for i in range(nr - 1):                       # caras radiales internas: un flujo, dos celdas
            for j in range(nz):
                q = 0.5 * (lr[i + 1, j] + lr[i, j]) * g_r_geo[i, j] * (T[i + 1, j] - T[i, j])
                Q[i, j] += q; Q[i + 1, j] -= q
        for i in range(nr):                           # caras axiales internas
            for j in range(nz - 1):
                q = 0.5 * (lz[i, j + 1] + lz[i, j]) * g_z_geo[i, j] * (T[i, j + 1] - T[i, j])
                Q[i, j] += q; Q[i, j + 1] -= q
        for j in range(nz):                           # convección en r_in y r_out
            Q[0, j] += H[0] * 2.0 * np.pi * r[0] * alto[j] * (Tg - T[0, j])
            Q[nr - 1, j] += H[1] * 2.0 * np.pi * r[nr - 1] * alto[j] * (Tg - T[nr - 1, j])
        for i in range(nr):                           # convección en z inferior y superior
            Q[i, 0] += H[2] * A_z[i] * (Tg - T[i, 0])
            Q[i, nz - 1] += H[3] * A_z[i] * (Tg - T[i, nz - 1])
        n_ev = ev_tab.shape[0]
        for i in range(nr):                           # balance de entalpía e inversión (tabla cada 1 °C)
            for j in range(nz):
                E_new = _interp_uniforme(T[i, j], 0.0, 1.0, ev_tab) + dt * Q[i, j] / (A_z[i] * alto[j])
                k = min(max(int(T[i, j]), 0), n_ev - 2)
                while k < n_ev - 2 and E_new > ev_tab[k + 1]:
                    k += 1
                while k > 0 and E_new < ev_tab[k]:
                    k -= 1
                frac = (E_new - ev_tab[k]) / (ev_tab[k + 1] - ev_tab[k])
                Tn[i, j] = k + min(max(frac, 0.0), 1.0)

    @njit(cache=False)
    def _ciclo_nb(th, Th, tc, Tc, i_fin_meseta, T_umbral, t_perm, H, dt, lam_ref, ev_tab, lg_tab, r, dr, k_fis,
                  t_g_tab, rho_g_tab, cp_g_tab, k_en, A_z, alto, g_r_geo, g_z_geo, i_m, j_m):
        """Ciclo completo de las 4 bobinas con un perfil de calentamiento (th, Th) dado."""
        nb = H.shape[0]
        nr, nz = r.shape[0], alto.shape[0]
        UA, T_amb, eta, P_vent, V_gas, t_lim = k_en[0], k_en[1], k_en[2], k_en[3], k_en[4], k_en[5]
        T = np.full((nb, nr, nz), 25.0)
        Tn = np.empty((nb, nr, nz))
        pico = T.copy()                                  # temperatura máxima alcanzada por cada nodo
        lr = np.empty((nr, nz)); lz = np.empty((nr, nz)); Qn = np.empty((nr, nz))
        cold_max = np.full(nb, 25.0)
        nmax = int(t_lim / 600.0) + 5
        m_t = np.zeros(nmax); m_cold = np.zeros((nmax, nb)); m_hot = np.zeros((nmax, nb))
        m_dT = np.zeros((nmax, nb)); m_gas = np.zeros(nmax); m_corte = np.zeros(nmax)
        n_m = 0
        E_bob = 0.0; E_comb = 0.0; E_vent = 0.0; P_max = 0.0
        t_umb = -1.0
        t = 0.0; t_prox = 0.0; cortado = False; t_corte = -1.0; Tg_corte = 0.0; tc0 = 0.0
        Tg_prev = 0.0; primero = True
        while t < t_lim:
            frio_min = 1e9                               # nodo más frío de las 4 bobinas
            for k in range(nb):
                cold_max[k] = max(cold_max[k], T[k, i_m, j_m])
                for i in range(nr):
                    for j in range(nz):
                        if T[k, i, j] < frio_min:
                            frio_min = T[k, i, j]
            if t_umb < 0.0 and frio_min >= T_umbral:
                t_umb = t
            if (not cortado) and t_umb >= 0.0 and t - t_umb >= t_perm - 1e-6:
                cortado = True
                t_corte = t
                Tg_corte = np.interp(t, th, Th)
                # punto de la rama de bajada del CSV con gas <= gas actual
                tc0 = tc[tc.shape[0] - 1]
                for j in range(i_fin_meseta, tc.shape[0]):
                    if Tc[j] <= Tg_corte:
                        if j == i_fin_meseta:
                            tc0 = tc[j]
                        else:
                            tc0 = tc[j - 1] + (Tg_corte - Tc[j - 1]) * (tc[j] - tc[j - 1]) / (Tc[j] - Tc[j - 1])
                        break
            if cortado:
                Tg = min(Tg_corte, np.interp(tc0 + (t - t_corte), tc, Tc))
            else:
                Tg = np.interp(t, th, Th)

            if not cortado:                              # energía solo con el calentador encendido
                Q = 0.0
                for k in range(nb):
                    s_in = 0.0; s_out = 0.0; s_bot = 0.0; s_top = 0.0
                    for j in range(nz):
                        s_in += alto[j] * (Tg - T[k, 0, j])
                        s_out += alto[j] * (Tg - T[k, nr - 1, j])
                    for i in range(nr):
                        s_bot += A_z[i] * (Tg - T[k, i, 0])
                        s_top += A_z[i] * (Tg - T[k, i, nz - 1])
                    Q += (H[k, 0] * 2.0 * np.pi * r[0] * s_in + H[k, 1] * 2.0 * np.pi * r[nr - 1] * s_out
                          + H[k, 2] * s_bot + H[k, 3] * s_top)
                dE_inv = 0.0
                if not primero:
                    dE_inv = V_gas * np.interp(Tg, t_g_tab, rho_g_tab) * np.interp(Tg, t_g_tab, cp_g_tab) * (Tg - Tg_prev)
                P_cal = Q + dE_inv / dt + UA * (Tg - T_amb)
                E_bob += Q * dt
                E_comb += max(P_cal, 0.0) / eta * dt
                E_vent += P_vent * dt
                P_max = max(P_max, P_cal)
            Tg_prev = Tg
            primero = False

            if t >= t_prox and n_m < nmax:
                m_t[n_m] = t; m_gas[n_m] = Tg; m_corte[n_m] = 1.0 if cortado else 0.0
                for k in range(nb):
                    hot = -1e9; low = 1e9
                    for i in range(nr):
                        for j in range(nz):
                            hot = max(hot, T[k, i, j]); low = min(low, T[k, i, j])
                    m_cold[n_m, k] = low
                    m_hot[n_m, k] = hot; m_dT[n_m, k] = hot - low
                n_m += 1
                t_prox += 600.0

            for k in range(nb):
                _paso_nb(T[k], Tn[k], Tg, H[k], dt, lam_ref, ev_tab, lg_tab, r, dr, k_fis, A_z, alto, g_r_geo, g_z_geo, lr, lz, Qn)
            for k in range(nb):
                for i in range(nr):
                    for j in range(nz):
                        T[k, i, j] = Tn[k, i, j]
                        if Tn[k, i, j] > pico[k, i, j]:
                            pico[k, i, j] = Tn[k, i, j]
            t += dt

            if cortado:                                  # terminar cuando los 4 cold spots ya pasaron su máximo
                bajando = True
                for k in range(nb):
                    if not (T[k, i_m, j_m] < cold_max[k] - 0.5):
                        bajando = False
                if (bajando and t - t_corte > 600.0) or t - t_corte > 5.0 * 3600.0:
                    break
                if tc0 + (t - t_corte) >= tc[tc.shape[0] - 1]:
                    break
        return (t_umb, t_corte, E_bob, E_comb, E_vent, P_max, pico, m_t[:n_m], m_gas[:n_m], m_corte[:n_m],
                m_cold[:n_m], m_hot[:n_m], m_dT[:n_m])

    # ---- Datos fijos del evaluador ----
    _H_arr = np.array([[hh['r_in'], hh['r_out'], hh['z_bot'], hh['z_top']] for hh in H_BOBINAS], dtype=np.float64)
    _k_fis = np.array([S, b, epsilon, psi, sigma, sigma_p, TAN_THETA], dtype=np.float64)
    _k_en = np.array([U_PERDIDAS * A_CAMPANA, T_AMBIENTE, ETA_CALENTADOR, P_VENTILADOR_KW * 1000.0,
                      V_LIBRE_GAS, 35.0 * 3600.0], dtype=np.float64)
    _tc = np.array(t_puntos_seg, dtype=np.float64)
    _Tc = np.array(T_puntos, dtype=np.float64)
    T_GAS_MAX = float(T_max_gas)

    def simular_perfil(th_s, Th_C, mat):
        """Simula un ciclo con el perfil de calentamiento dado (el gas se mantiene en el último valor hasta el corte)."""
        dt = min(calcular_dt_estable(mat), DT_MAX)
        s = _ciclo_nb(np.asarray(th_s, dtype=np.float64), np.asarray(Th_C, dtype=np.float64), _tc, _Tc, idx_fin_meseta,
                      T_UMBRAL, T_PERMANENCIA_H * 3600.0, _H_arr, dt, np.array(mat['lambda'], dtype=np.float64), tabla_entalpia(mat),
                      np.asarray(_lam_tab, dtype=np.float64), r, dr, _k_fis, _T_tab_C, _rho_tab, _cp_tab,
                      _k_en, A_Z, ALTO_CELDA, G_R_GEO, G_Z_GEO, idx_r_mid, idx_z_mid)
        claves = ('t_umbral', 't_corte', 'E_bob', 'E_comb', 'E_vent', 'P_max', 'pico', 't', 'gas', 'cortado',
                  'cold', 'hot', 'dT')
        res = dict(zip(claves, s))
        res['alcanzo_corte'] = res['t_corte'] >= 0
        res['t_cal_h'] = (res['t_corte'] if res['alcanzo_corte'] else _k_en[5]) / 3600.0
        res['costo'] = (res['E_comb'] / 3.6e6 * PRECIO_COMBUSTIBLE_USD_KWH
                        + res['E_vent'] / 3.6e6 * PRECIO_ELECTRICIDAD_USD_KWH
                        + C_HORA_USD * res['t_cal_h'])
        return res

    T_GAS_ARRANQUE = float(np.interp(HORA_FIN_ARRANQUE * 3600.0, t_puntos_seg, T_puntos))
    _H_CTRL = np.concatenate([[HORA_FIN_ARRANQUE], HORAS_NODOS, [HORA_INICIO_MESETA]]) * 3600.0
    _BASE_NODOS = np.interp(HORAS_NODOS * 3600.0, t_puntos_seg, T_puntos)
    _T_CAL_S = np.unique(np.concatenate([t_puntos_seg[:idx_max_gas + 1], _H_CTRL]))   # puntos del CSV + nodos
    _T_CAL_C = np.interp(_T_CAL_S, t_puntos_seg, T_puntos)

    def perfil_desde_x(x):
        """x = [8 temperaturas de nodo, T_meseta] -> curva de calentamiento (t_s, T).
        La curva es la del CSV más una corrección lineal entre nodos: corrección = x - valor base. Así, con
        x = valores base se obtiene EXACTAMENTE el benchmark. T_meseta es el nivel que se mantiene hasta el corte
        (en el benchmark, el máximo del CSV); desde la hora de inicio de meseta la corrección es constante."""
        d = np.concatenate([[0.0], x[:8] - _BASE_NODOS, [x[8] - T_GAS_MAX]])
        Th = np.minimum(_T_CAL_C + np.interp(_T_CAL_S, _H_CTRL, d), min(x[8], T_GAS_MAX))
        return _T_CAL_S, Th

    def evaluar_x(x, mat):
        th, Th = perfil_desde_x(x)
        return simular_perfil(th, Th, mat)

    def benchmark_csv(mat):
        """Benchmark: rampa del CSV hasta T_MESETA_GAS, se mantiene, y se apaga con el criterio del caso."""
        n = idx_max_gas + 1
        return simular_perfil(t_puntos_seg[:n], T_puntos[:n], mat)

    # ---- Límites obtenidos del benchmark (en función de la TEMPERATURA, no del tiempo) ----
    def _curvas_por_temperatura(res):
        """Para cada bobina: (T cold spot, ΔT interno) y (T hot spot, rapidez de calentamiento °C/h) mientras calienta."""
        on = res['cortado'] == 0
        t_h = res['t'][on] / 3600.0
        cold, hot, dT = res['cold'][on], res['hot'][on], res['dT'][on]
        rampa = np.diff(hot, axis=0) / np.diff(t_h)[:, None]
        hot_med = 0.5 * (hot[1:] + hot[:-1])
        return cold, dT, hot_med, rampa

    def _bin(T):
        return np.clip(((T - BORDES_BIN[0]) / ANCHO_BIN).astype(int), 0, len(BORDES_BIN) - 1)

    def _envolvente(Tx, val):
        env = np.full(len(BORDES_BIN), np.nan)
        for k, v in zip(_bin(Tx), val):
            env[k] = v if np.isnan(env[k]) else max(env[k], v)
        ok = np.where(~np.isnan(env))[0]
        for k in np.where(np.isnan(env))[0]:                      # intervalos no visitados: el visitado más cercano
            env[k] = env[ok[np.argmin(np.abs(ok - k))]]
        return env

    def construir_limites(ref):
        cold, dT, hot_med, rampa = _curvas_por_temperatura(ref)
        return {
            'dT': [_envolvente(cold[:, i], dT[:, i]) for i in range(N_BOBINAS)],
            'rampa': [_envolvente(hot_med[:, i], rampa[:, i]) for i in range(N_BOBINAS)],
            'caliente': ref['pico'].max(axis=(1, 2)),
            'uniformidad': ref['pico'].max(axis=(1, 2)) - ref['pico'].min(axis=(1, 2)),
            'potencia': ref['P_max'],
        }

    def violaciones(res, lim, kappa=KAPPA):
        """Excesos sobre cada límite (en sus unidades). Todo en cero = perfil factible."""
        cold, dT, hot_med, rampa = _curvas_por_temperatura(res)
        frio_bobina = res['pico'].min(axis=(1, 2))
        v = {'frio': float(np.sum(np.maximum(T_UMBRAL - frio_bobina - TOL['frio'], 0.0)))
                     + (0.0 if res['alcanzo_corte'] else 1.0)}      # sin completar la permanencia no es válido
        ex_dT = ex_r = 0.0
        for i in range(N_BOBINAS):
            ex_dT += max(float(np.max(dT[:, i] - kappa * lim['dT'][i][_bin(cold[:, i])])) - TOL['dT'], 0.0)
            ex_r += max(float(np.max(rampa[:, i] - kappa * lim['rampa'][i][_bin(hot_med[:, i])])) - TOL['rampa'], 0.0)
        v['dT'], v['rampa'] = ex_dT, ex_r
        unif = res['pico'].max(axis=(1, 2)) - res['pico'].min(axis=(1, 2))
        v['uniformidad'] = float(np.sum(np.maximum(unif - kappa * lim['uniformidad'] - TOL['uniformidad'], 0.0)))
        v['caliente'] = float(np.sum(np.maximum(res['pico'].max(axis=(1, 2)) - lim['caliente'] - TOL['caliente'], 0.0)))
        v['potencia'] = max(res['P_max'] / lim['potencia'] - 1.0 - TOL['potencia'], 0.0)
        return v

    def penalizacion(v):
        return sum(v[k] / ESCALA[k] + (v[k] / ESCALA[k]) ** 2 for k in v)

    def es_factible(v):
        return all(val <= 1e-9 for val in v.values())

    # ---- Propuesta de vecino ----
    def proyectar(x):
        """Respeta el límite del equipo: gas <= meseta del benchmark."""
        y = x.copy()
        y[8] = min(y[8], T_GAS_MAX)
        return y

    def proponer(x, amp, rng):
        """Multiplica UNA variable al azar del perfil actual por b ~ U(1-amp, 1+amp)."""
        for _ in range(100):
            k = rng.integers(len(x))
            y = x.copy()
            y[k] = x[k] * rng.uniform(1.0 - amp, 1.0 + amp)
            # se recorta entre sus vecinos para que el gas no baje durante el calentamiento
            bajo = T_GAS_ARRANQUE if k == 0 else x[k - 1]
            alto = T_GAS_MAX if k == 8 else x[k + 1]
            y[k] = min(max(y[k], bajo), alto)
            y = proyectar(y)
            if np.max(np.abs(y - x)) > 1e-6:       # no gastar evaluaciones en un perfil idéntico
                return y
        return x.copy()

    # ---- Recocido simulado ----
    def recocido_simulado(mat, x0, lim, costo_base, semilla, n_iter=SA_ITERACIONES, nombre=''):
        rng = np.random.default_rng(semilla)

        def medir(x):
            res = evaluar_x(x, mat)
            v = violaciones(res, lim)
            return {'x': x, 'costo': res['costo'], 't_cal_h': res['t_cal_h'], 'v': v, 'pen': penalizacion(v)}

        def J(c, mu):
            return c['costo'] / costo_base + mu * c['pen']

        actual = medir(x0)
        mejor = actual if es_factible(actual['v']) else None
        tau0 = DJ_INICIAL / (-np.log(P_ACEPTA_INICIAL))
        tauf = DJ_FINAL / (-np.log(P_ACEPTA_FINAL))

        historia = []
        for it in range(n_iter):
            avance = it / max(n_iter - 1, 1)
            tau = tau0 * (tauf / tau0) ** avance                       # enfriamiento geométrico
            mu = MU_INICIAL * (MU_FINAL / MU_INICIAL) ** avance        # penalizaciones cada vez más duras
            amp = AMP_B_INICIAL * (AMP_B_FINAL / AMP_B_INICIAL) ** avance
            cand = medir(proponer(actual['x'], amp, rng))
            dJ = J(cand, mu) - J(actual, mu)                           # ambos con el mismo mu
            acepta = dJ <= 0 or rng.random() < np.exp(-dJ / tau)
            if acepta:
                actual = cand
            if es_factible(cand['v']) and (mejor is None or cand['costo'] < mejor['costo']):
                mejor = cand
            historia.append((it, tau, mu, amp, dJ, int(acepta), J(actual, mu), actual['costo'], actual['pen'],
                             mejor['costo'] if mejor else np.nan))
            if (it + 1) % max(n_iter // 6, 1) == 0:
                print(f"  {nombre} semilla {semilla} | it {it + 1:5d}/{n_iter} | tau={tau:.2e} | actual={actual['costo']:.1f} USD "
                      f"(pen={actual['pen']:.2f}) | mejor factible=" + (f"{mejor['costo']:.1f} USD" if mejor else "ninguno"))
        columnas = ['it', 'tau', 'mu', 'amp_b', 'dJ', 'aceptado', 'J_actual', 'costo_actual', 'pen_actual', 'costo_mejor_factible']
        return mejor, pd.DataFrame(historia, columns=columnas), tau0, tauf

    # ---- Ejecución ----
    x_inicial = np.concatenate([_BASE_NODOS, [T_GAS_MAX]])      # = benchmark
    resumen_sa, perfiles_sa, figuras_sa = [], {}, {}
    for acero, mat_sa in (('1010', ACERO_1010), ('1006', ACERO_1006)):
        print(f"\n=== Optimización SAE {acero} (kappa = {KAPPA}, c_hora = {C_HORA_USD} USD/h) ===")
        ref = benchmark_csv(mat_sa)
        lim = construir_limites(ref)
        assert es_factible(violaciones(ref, lim, max(KAPPA, 1.0))) or KAPPA < 1.0, "El benchmark debe cumplir sus propios límites"
        r0 = evaluar_x(x_inicial, mat_sa)
        v0 = violaciones(r0, lim)
        print(f"  Benchmark: t_cal={ref['t_cal_h']:.2f} h | combustible={ref['E_comb'] / 3.6e6:.0f} kWh | costo={ref['costo']:.1f} USD")
        print(f"  Punto inicial (9 variables): t_cal={r0['t_cal_h']:.2f} h | costo={r0['costo']:.1f} USD | "
              f"violaciones={ {k: round(val, 3) for k, val in v0.items() if val > 0} }")
        corridas = []
        for semilla in SA_SEMILLAS:
            mejor, hist, tau0, tauf = recocido_simulado(mat_sa, x_inicial, lim, ref['costo'], semilla, nombre=f'SAE {acero}')
            hist.to_csv(f'sa_historia_acero_{acero}_semilla_{semilla}.csv', index=False)
            print(f"  semilla {semilla}: tau0={tau0:.3e} -> tau_final={tauf:.3e} | mejor factible = "
                  + (f"{mejor['costo']:.1f} USD ({100 * (1 - mejor['costo'] / ref['costo']):.2f} % de ahorro), t_cal={mejor['t_cal_h']:.2f} h"
                     if mejor else "ninguno"))
            corridas.append((mejor, hist, semilla))
        factibles = [c for c in corridas if c[0] is not None]
        if factibles and min(c[0]['costo'] for c in factibles) < ref['costo']:
            mejor, hist, semilla = min(factibles, key=lambda c: c[0]['costo'])
            res_opt = evaluar_x(mejor['x'], mat_sa)
            x_opt = mejor['x']
        else:
            print("  Ningún perfil factible mejoró al benchmark: se conserva el benchmark.")
            mejor, hist, semilla = corridas[0]
            res_opt, x_opt = ref, x_inicial
        for nombre_caso, res, x in (('Benchmark', ref, None), ('Optimizado', res_opt, x_opt)):
            fila = {'Acero': acero, 'Caso': nombre_caso, 'kappa': KAPPA,
                    't calentamiento (h)': round(res['t_cal_h'], 2),
                    'Combustible (kWh)': round(res['E_comb'] / 3.6e6),
                    'Ventilador (kWh)': round(res['E_vent'] / 3.6e6),
                    'Costo (USD)': round(res['costo'], 1),
                    'Ahorro (%)': round(100 * (1 - res['costo'] / ref['costo']), 2),
                    'Último nodo llega al umbral (h)': round(res['t_umbral'] / 3600.0, 2),
                    'Nodo más frío: pico (°C)': round(float(res['pico'].min()), 1),
                    'Hot spot máx. (°C)': round(float(res['pico'].max()), 1),
                    'Potencia máx. calentador (kW)': round(res['P_max'] / 1000.0)}
            for k, nom in enumerate(NOMBRES_VAR):
                fila[nom] = round(float((x if x is not None else x_inicial)[k]), 1)
            resumen_sa.append(fila)
        figuras_sa[acero] = (ref, res_opt, hist, semilla)
        # variables óptimas con toda la precisión (los límites son sensibles al redondeo)
        pd.DataFrame({'variable': NOMBRES_VAR, 'valor': x_opt}).to_csv(f'variables_optimas_acero_{acero}.csv', index=False, float_format='%.10f')
        pd.DataFrame({'t_h': res_opt['t'] / 3600.0, 'Tg_C': res_opt['gas']}).to_csv(f'perfil_gas_optimizado_acero_{acero}.csv', index=False)

    df_sa = pd.DataFrame(resumen_sa)
    print("\nResultados de la optimización:")
    print(df_sa.T.to_string(header=False))
    df_sa.to_csv('tabla_optimizacion_sa.csv', index=False)

    fig_sa, axs_sa = plt.subplots(3, 2, figsize=(16, 13))
    for col, acero in enumerate(('1010', '1006')):
        ref, opt, hist, semilla = figuras_sa[acero]
        ax = axs_sa[0, col]
        ax.plot(ref['t'] / 3600.0, ref['gas'], color='gray', linestyle='--', label='Gas - benchmark')
        ax.plot(opt['t'] / 3600.0, opt['gas'], color='crimson', label='Gas - optimizado')
        ax.plot(ref['t'] / 3600.0, ref['cold'].min(axis=1), color='navy', linestyle='--', label='Nodo más frío - benchmark')
        ax.plot(opt['t'] / 3600.0, opt['cold'].min(axis=1), color='green', label='Nodo más frío - optimizado')
        ax.axhline(T_UMBRAL, color='purple', linestyle=':')
        ax.set_title(f'SAE {acero}: perfiles', fontweight='bold'); ax.set_xlabel('Tiempo (h)'); ax.set_ylabel('T (°C)')
        ax.legend(fontsize=8); ax.grid(alpha=0.4)
        ax = axs_sa[1, col]
        ax.plot(hist['it'], hist['costo_actual'], color='steelblue', linewidth=0.8, label='Costo del perfil actual')
        ax.plot(hist['it'], hist['costo_mejor_factible'], color='black', linewidth=2, label='Mejor perfil factible')
        ax.axhline(ref['costo'], color='gray', linestyle='--', label='Benchmark')
        ax.set_title(f'Convergencia (semilla {semilla})', fontweight='bold'); ax.set_xlabel('Iteración'); ax.set_ylabel('USD')
        ax.legend(fontsize=8); ax.grid(alpha=0.4)
        ax = axs_sa[2, col]
        ax.semilogy(hist['it'], hist['tau'], color='darkorange', label='tau (temperatura de Metrópolis)')
        ax2 = ax.twinx()
        ax2.plot(hist['it'], hist['aceptado'].rolling(max(len(hist) // 20, 1), min_periods=1).mean() * 100, color='teal', label='Aceptación (%)')
        ax2.set_ylabel('Aceptación (%)'); ax.set_ylabel('tau'); ax.set_xlabel('Iteración')
        ax.set_title('Enfriamiento y tasa de aceptación', fontweight='bold'); ax.grid(alpha=0.4)
        ax.legend(loc='upper right', fontsize=8); ax2.legend(loc='center right', fontsize=8)
    fig_sa.tight_layout()
    fig_sa.savefig('optimizacion_recocido_simulado.png', dpi=180, bbox_inches='tight')
    plt.show()
