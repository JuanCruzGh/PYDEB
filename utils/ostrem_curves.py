# -*- coding: utf-8 -*-
"""
ostrem_curves.py

Curvas de Østrem de los cuatro sitios con detrito: ablación anual simulada en
función del espesor del detrito, con el forzante de cada sitio. Da los datos de
la Fig. 7 del manuscrito, que dibuja plots_main_manuscript.py (D20.5).

Curvas por sitio
  - Central: k y z0 de config.py (congelado, D20.1).
  - Banda de equifinalidad: entre los dos pares (k, z0) ACEPTABLES del barrido
    (D19.2) que dan la ablación mínima y la máxima en la última lectura de la
    baliza (barrido_detrito_k_z0_todas_las_combinaciones.csv). En 4500-T y
    4600-T k está fijo (D19.6), así que la banda solo varía z0. En cada espesor
    la banda es el mínimo y el máximo de las tres curvas.
  - d = 0 (hielo descubierto): CleanIceModel con el forzante del sitio y los
    parámetros de hielo de REF_ICE (4500-I: la única calibración de hielo
    aceptable; el z0 de 4600-I es un valor efectivo, D19.7).
  - El resto de los parámetros (rho_d, c_d, epsilon y albedo del detrito) es el
    de config.py.

Ventana y tasa anual
  - Por sitio, desde el relevamiento de la baliza más cercano a WINDOW_START
    (instalación o lectura) hasta la última lectura. En los sitios DC es la
    lectura de feb-2024; en los T, la instalación de feb-2024.
  - Medida: (acumulada final - acumulada inicial) / días x 365; error =
    raíz de la suma de los cuadrados de los dos errores, / días x 365.
  - Simulada: ablación diaria rellenada (gapfill.py, D13.1) sumada en la misma
    ventana, / días x 365. Simulación y relleno idénticos a sweep_parameters.py.

Celdas
    0. Configuración: rutas, módulos del modelo, constantes y opciones.
    1. Balizas: ventana, espesor y tasa medida por sitio  -> CSV (no simula)
    2. Pares de la banda de equifinalidad (desde el barrido).
    3. Funciones: forzantes, simulación y tasa anual.
    4. Simulación de las curvas (~40 min)  -> CSV
    5. Control: tasa simulada en el espesor de la baliza vs medida.

Salidas (outputs/ostrem_curves/):
    ostrem_familia_curvas.csv    site, d_m, ablation_opt, ablation_band_min,
                                 ablation_band_max (m w.e. a-1; d_m = 0 es hielo)
    ostrem_familia_balizas.csv   site, d_m, d_err, rate, rate_err (m w.e. a-1),
                                 date_start, date_end
    ostrem_parametros_banda.csv  site, curva, k, z0 de cada curva simulada
"""

# %% 0. CONFIGURACIÓN
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del paquete
PYDEB_DIR   = os.path.join(ROOT, "scripts", "PYDEB_rev1")
INPUT_DIR   = os.path.join(ROOT, "datasets", "forcings_v2")
STAKES_XLSX = os.path.join(ROOT, "datasets", "ablation_stakes_v1.xlsx")
SWEEP_CSV   = os.path.join(ROOT, "outputs", "sweep_parameters",
                           "barrido_detrito_k_z0_todas_las_combinaciones.csv")
OUT_DIR     = os.path.join(ROOT, "outputs", "ostrem_curves")
os.makedirs(OUT_DIR, exist_ok=True)
CURVES_CSV = os.path.join(OUT_DIR, "ostrem_familia_curvas.csv")
STAKES_CSV = os.path.join(OUT_DIR, "ostrem_familia_balizas.csv")
PAIRS_CSV  = os.path.join(OUT_DIR, "ostrem_parametros_banda.csv")

# Usar siempre los módulos de scripts/PYDEB_rev1 aunque la sesión tenga
# cargados otros con el mismo nombre.
if PYDEB_DIR in sys.path:
    sys.path.remove(PYDEB_DIR)
sys.path.insert(0, PYDEB_DIR)
for _m in ("config", "H", "Lat", "Lup", "P", "G", "DEBmodel", "CleanIceModel",
           "debristemp", "gapfill"):
    sys.modules.pop(_m, None)

from CleanIceModel import CleanIceModel                     # noqa: E402
from config import CONSTANTS, MODEL, SITES                  # noqa: E402
from DEBmodel import DEBmodel                               # noqa: E402
from gapfill import (GAP_MIN_HOURS_VALID, GAP_SNOW_FRAC,    # noqa: E402
                     fill_daily_gaps)

# Constantes físicas y de la discretización (las mismas que DEBruncode.py)
g     = CONSTANTS["g"];     k_vk  = CONSTANTS["k_vk"];  sigma = CONSTANTS["sigma"]
Rgas  = CONSTANTS["Rgas"];  Mair  = CONSTANTS["Mair"]
L_v   = CONSTANTS["L_v"];   L_f   = CONSTANTS["L_f"];   L_s   = CONSTANTS["L_s"]
rho_w = CONSTANTS["rho_w"]; c_w   = CONSTANTS["c_w"];   c_ad  = CONSTANTS["c_ad"]
rho_i = CONSTANTS["rho_i"]; T_f   = CONSTANTS["T_f"]
timestep = MODEL["timestep"]
z_a      = MODEL["z_a"]
range_   = MODEL["range_"]
N        = max(MODEL["N"], 10)

CRITICAL_VARS = ['t_a_k', 'rh_a_per', 'u_ms', 'sdown_wm2', 'ldown_wm2', 'p_a_pa']

# Opciones
FAST_TEST    = False                     # True: 3 espesores, para probar
WINDOW_START = pd.Timestamp("2024-02-18")
DAYS_YEAR    = 365.0
REF_ICE      = "4500_I"                  # parámetros del hielo en d = 0
SITES_DEBRIS = ["4400_DC", "4500_DC", "4500_T", "4600_T"]
D_GRID = (np.array([0.01, 0.10, 0.50]) if FAST_TEST else
          np.array([0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.09, 0.13,
                    0.19, 0.28, 0.40, 0.50, 0.68, 0.85, 1.00]))   # m


# %% 1. BALIZAS: VENTANA, ESPESOR Y TASA MEDIDA
st = pd.read_excel(STAKES_XLSX)
st['start_date'] = pd.to_datetime(st['start_date'])
st['end_date'] = pd.to_datetime(st['end_date'])

stake_rows = []
for site in SITES_DEBRIS:
    s = st[st['site'] == site].sort_values('end_date')
    surveys = pd.DataFrame(
        [{"date": s['start_date'].min(), "cum": 0.0, "err": 0.0}]          # instalación
        + [{"date": r['end_date'], "cum": r['cum_ablation_mweq'],
            "err": r['cum_ablation_err_mweq']} for _, r in s.iterrows()])
    s0 = surveys.loc[(surveys['date'] - WINDOW_START).abs().idxmin()]
    s1 = surveys.iloc[-1]
    days = (s1['date'] - s0['date']).days
    stake_rows.append({
        "site": site, "d_m": float(s['d_m'].iloc[0]), "d_err": float(s['d_err_m'].iloc[0]),
        "rate": (s1['cum'] - s0['cum']) / days * DAYS_YEAR,
        "rate_err": float(np.hypot(s0['err'], s1['err'])) / days * DAYS_YEAR,
        "date_start": s0['date'].normalize(), "date_end": s1['date'].normalize()})
STAKE_RATES = pd.DataFrame(stake_rows).set_index("site")
STAKE_RATES.reset_index().to_csv(STAKES_CSV, index=False)
print("Tasa medida por sitio (m w.e. a-1):")
print(STAKE_RATES.round(3).to_string())
print(f"Guardado: {STAKES_CSV}")


# %% 2. PARES DE LA BANDA DE EQUIFINALIDAD (desde el barrido)
sweep = pd.read_csv(SWEEP_CSV, parse_dates=["end_date"])
sweep = sweep[sweep["aceptable_sitio"].astype(str).str.lower().isin(["true", "1"])]
last = sweep.loc[sweep.groupby(["site", "k", "z0"])["end_date"].idxmax()]

PAIRS = {}
for site in SITES_DEBRIS:
    cfg = SITES[site]
    acc = last[last["site"] == site]
    if acc.empty:
        raise ValueError(f"{site}: no hay combinaciones aceptables en {SWEEP_CSV}. "
                         "¿Se corrió sweep_parameters.py con FAST_TEST = True? "
                         "La banda necesita el barrido completo.")
    lo, hi =acc.loc[acc["sim_mid"].idxmin()], acc.loc[acc["sim_mid"].idxmax()]
    PAIRS[site] = {"opt": (cfg["k_d"], cfg["z_0_d"]),
                   "band_lo": (float(lo["k"]), float(lo["z0"])),
                   "band_hi": (float(hi["k"]), float(hi["z0"]))}
pairs_tab = pd.DataFrame([{"site": s, "curva": c, "k": kz[0], "z0": kz[1]}
                          for s, p in PAIRS.items() for c, kz in p.items()])
print("\nCurvas por sitio (k, z0):")
print(pairs_tab.round(4).to_string(index=False))


# %% 3. FUNCIONES: FORZANTES, SIMULACIÓN Y TASA ANUAL
def load_forcing(cfg, date_start, date_end):
    """
    Forzantes de un sitio entre dos fechas, como arreglos para la simulación,
    con el calendario diario y las marcas de día incompleto y de día con nieve
    que usa el relleno de vacíos (igual que sweep_parameters.py).
    """
    data = pd.read_csv(os.path.join(INPUT_DIR, cfg["meteo_file"]),
                       na_values=['NaN', 'NA', 'null', '', ' ', 'nan', 'N/A'])
    data['date'] = pd.to_datetime(data['date'])
    data = data[(data['date'] >= date_start) & (data['date'] < date_end)].copy()
    cal = pd.date_range(date_start, date_end - pd.Timedelta(days=1), freq='D')
    snow_daily = (data.set_index('date')['snow_presence'].fillna(0)
                  .resample('D').mean().reindex(cal).fillna(0))
    snowy_day = (snow_daily >= GAP_SNOW_FRAC).values

    data = data.dropna(subset=CRITICAL_VARS).reset_index(drop=True)
    data['r_mm'] = data['r_mm'].fillna(0.0)
    data['snow_presence'] = data['snow_presence'].fillna(0).astype(int)
    data['rh_sfc_per'] = data['rh_sfc_per'].clip(upper=100.0).fillna(100.0)

    dates = data['date'].values
    T_a_C = data['t_a_k'].to_numpy(float) - 273.15
    p_a = data['p_a_pa'].to_numpy(float)
    e_s = 610.8 * np.exp(17.27 * T_a_C / (237.3 + T_a_C))
    e_a = data['rh_a_per'].to_numpy(float) * e_s / 100.0
    q_a = 0.622 * e_a / (p_a - 0.378 * e_a)
    dt_h = np.diff(dates).astype('timedelta64[s]').astype(float) / 3600.0
    hours_valid = (pd.Series(1.0, index=pd.DatetimeIndex(dates))
                   .resample('D').count().reindex(cal, fill_value=0))
    gap_day = (hours_valid < GAP_MIN_HOURS_VALID).values
    return {"dates": dates, "T_a_C": T_a_C,
            "Sdown": data['sdown_wm2'].to_numpy(float),
            "Ldown": data['ldown_wm2'].to_numpy(float),
            "u": data['u_ms'].to_numpy(float), "q_a": q_a,
            "RH_sfc": data['rh_sfc_per'].to_numpy(float),
            "r_ms": data['r_mm'].to_numpy(float) / (1000.0 * timestep),
            "p_a": p_a, "snow": data['snow_presence'].to_numpy(int),
            "reset": np.concatenate([[False], dt_h > 3.0]),   # vacío > 3 h
            "nt": len(data), "cal": cal,
            "gap_day": gap_day, "snowy_day": snowy_day}


def simulate_debris(F, cfg, d, k_d, z_0_d):
    """
    Fusión bajo detrito acumulada (m w.e.) en cada hora válida, para un espesor
    d. El perfil de temperatura del detrito se reinicia después de un vacío de
    más de 3 h y bajo nieve; bajo nieve no hay fusión.
    """
    T_s_in = float(F["T_a_C"][0])
    T_d_in = np.linspace(T_s_in, T_f, N, dtype=np.float64)[:-1]
    cum, cum_arr = 0.0, np.empty(F["nt"])
    for t in range(F["nt"]):
        Ta = float(F["T_a_C"][t])
        if F["reset"][t] or F["snow"][t] == 1:
            T_s_in = Ta
            T_d_in = np.linspace(Ta, T_f, N, dtype=np.float64)[:-1]
        if F["snow"][t] != 1:
            res = DEBmodel(
                timestep, float(F["Sdown"][t]), float(F["Ldown"][t]), Ta,
                float(F["u"][t]), float(F["q_a"][t]), float(F["RH_sfc"][t]),
                float(F["r_ms"][t]), T_s_in, T_d_in, d, z_a, z_0_d,
                k_d, cfg["rho_d"], cfg["c_d"], cfg["epsilon_d"], cfg["albedo_d"],
                range_, N, g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, float(F["p_a"][t]))
            cum += float(res[0])
            T_s_in = float(res[1])
            T_d_in = np.array(res[2], dtype=np.float64)
        cum_arr[t] = cum
    return cum_arr


def simulate_ice(F, ice_cfg):
    """
    Ablación de hielo acumulada = fusión + sublimación - deposición (m w.e.),
    con la L del flujo (D11.1), con los parámetros de hielo de ice_cfg.
    """
    cum_arr = np.empty(F["nt"])
    cum = 0.0
    for t in range(F["nt"]):
        if F["snow"][t] != 1:
            res = CleanIceModel(
                timestep, float(F["Sdown"][t]), float(F["Ldown"][t]),
                float(F["T_a_C"][t]), float(F["u"][t]), float(F["q_a"][t]),
                float(F["r_ms"][t]), ice_cfg["albedo_i"], ice_cfg["epsilon_i"],
                ice_cfg["z_0_d"], g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, float(F["p_a"][t]), z_a)
            L_eff = L_s if float(res[1]) < T_f else L_v
            cum += float(res[0]) - float(res[6]) * timestep / L_eff / 1000.0
        cum_arr[t] = cum
    return cum_arr


def annual_rate(F, cum_arr):
    """
    Tasa anual (m w.e. a-1) de la ablación diaria rellenada (gapfill.py, D13.1):
    los días incompletos sin nieve toman la media de los días completos sin
    nieve en +-15 d.
    """
    daily = (pd.Series(np.diff(cum_arr, prepend=0.0), index=pd.DatetimeIndex(F["dates"]))
             .resample('D').sum().reindex(F["cal"], fill_value=0.0))
    fill = fill_daily_gaps(daily, F["gap_day"], ~F["snowy_day"]).to_numpy()
    return float((daily.values + fill).sum()) / len(F["cal"]) * DAYS_YEAR


# %% 4. SIMULACIÓN DE LAS CURVAS
t0 = time.time()
rows = []
for site in SITES_DEBRIS:
    cfg, w = SITES[site], STAKE_RATES.loc[site]
    F = load_forcing(cfg, w["date_start"], w["date_end"])
    ice = annual_rate(F, simulate_ice(F, SITES[REF_ICE]))
    curves = {name: np.array([annual_rate(F, simulate_debris(F, cfg, d, k, z0))
                              for d in D_GRID])
              for name, (k, z0) in PAIRS[site].items()}
    stack = np.vstack(list(curves.values()))
    rows.append(pd.DataFrame({"site": site, "d_m": 0.0, "ablation_opt": ice,
                              "ablation_band_min": ice, "ablation_band_max": ice}, index=[0]))
    rows.append(pd.DataFrame({"site": site, "d_m": D_GRID, "ablation_opt": curves["opt"],
                              "ablation_band_min": stack.min(axis=0),
                              "ablation_band_max": stack.max(axis=0)}))
    print(f"  {site}: listo ({(time.time() - t0) / 60:.1f} min)", flush=True)

CURVES = pd.concat(rows, ignore_index=True)
CURVES.to_csv(CURVES_CSV, index=False)
pairs_tab.to_csv(PAIRS_CSV, index=False)
print(f"Guardado: {CURVES_CSV}\n          {PAIRS_CSV}")


# %% 5. CONTROL: TASA SIMULADA EN EL ESPESOR DE LA BALIZA VS MEDIDA
CURVES = pd.read_csv(CURVES_CSV)
check = []
for site in SITES_DEBRIS:
    c, w = CURVES[CURVES["site"] == site].sort_values("d_m"), STAKE_RATES.loc[site]
    check.append({"site": site, "d_m": w["d_m"],
                  "rate_medida": w["rate"], "rate_err": w["rate_err"],
                  "rate_sim_opt": np.interp(w["d_m"], c["d_m"], c["ablation_opt"]),
                  "band_min": np.interp(w["d_m"], c["d_m"], c["ablation_band_min"]),
                  "band_max": np.interp(w["d_m"], c["d_m"], c["ablation_band_max"])})
print("Tasa en el espesor de la baliza (m w.e. a-1; interpolada en la curva):")
print(pd.DataFrame(check).round(3).to_string(index=False))
