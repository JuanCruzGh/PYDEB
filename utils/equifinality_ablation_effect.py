# -*- coding: utf-8 -*-
"""
equifinality_ablation_effect.py

Tabla 4 del manuscrito: parámetros optimizados frente a medidos y efecto de usar
las medianas medidas sin optimizar.

Para cada sitio se simula la ablación con dos juegos de parámetros y se
compara contra las balizas:
  opt   k y z0 adoptados en el barrido (config.py congelado, D20.1).
  meas  medianas medidas directamente:
          k  : amplitud térmica de los HOBO (Horton et al., 1983),
               thermal_conductivity.py. Los sitios de detrito delgado (4500-T y
               4600-T) no tienen HOBO y usan la de 4400-DC, como en D19.6.
          z0 : microtopografía del DEM de dron de feb-2024 (Rounce et al.,
               2015), z0_DEMestimation.py.
El resto de los parámetros (d, rho_d, c_d, epsilon y albedo del detrito,
albedo y epsilon del hielo) es el de config.py en ambos casos.

Columnas de la Tabla 4:
  k_opt, k_meas, rango de k aceptable, z0_opt, z0_meas, rango de z0 aceptable,
  RMSE_opt, RMSE_meas y Δabl = cambio de la ablación simulada total en los años
  hidrológicos 2023/24 y 2024/25 (HY_PERIOD) al pasar de opt a meas (%).
El RMSE se calcula contra las lecturas de baliza, en el período de cada baliza
(las lecturas son la excepción a la regla de años hidrológicos, D26.2). Δabl usa
los años hidrológicos, como la Fig. 6 (parameters_sensibility.py), para que la
Tabla 4 y la Fig. 6 compartan la base (D26.11). Control: abl_opt tiene que
coincidir con el abl_opt de sensibilidad_resumen.csv (mismo período y valores).
Los rangos aceptables (D19.2) salen de los resúmenes de sweep_parameters.py. En
los sitios de detrito delgado k está fijo (D19.6) y no tiene rango; 4600-I no
tiene combinación aceptable (D19.7).

La simulación, el relleno de vacíos (gapfill.py, D13.1) y la evaluación son los
mismos que en sweep_parameters.py:
  - estimación central = serie rellenada;
  - residuo = estimación central - observado, en todas las lecturas
    (también las de balizas perdidas, D19.1);
  - en hielo, ablación = fusión + sublimación neta, con la L del flujo (D11.1).
Como control, el RMSE_opt tiene que coincidir con el rmse_opt del barrido.

La envolvente de equifinalidad (Tabla S4) no se calcula acá: sale de la celda 4
de sweep_parameters.py.

Celdas
    0. Configuración: rutas, módulos del modelo y constantes.
    1. Parámetros: optimizados, medidos y rangos aceptables.
    2. Funciones: balizas, forzantes, simulación, relleno y evaluación.
    3. Simulación opt / meas por sitio: período de balizas y años
       hidrológicos (~2-3 min).
    4. Tabla 4.

Salida (outputs/sweep_parameters/):
    tabla4_parametros_optimizados_vs_medidos.csv
"""

# %% 0. CONFIGURACIÓN
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del paquete
PYDEB_DIR   = os.path.join(ROOT, "scripts", "PYDEB_rev1")
INPUT_DIR   = os.path.join(ROOT, "datasets", "forcings_v2")
STAKES_XLSX = os.path.join(ROOT, "datasets", "ablation_stakes_v1.xlsx")
SWEEP_DIR   = os.path.join(ROOT, "outputs", "sweep_parameters")
K_STATS_CSV = os.path.join(ROOT, "outputs", "thermal_conductivity",
                           "thermal_conductivity_k_estadisticos.csv")
Z0_STATS_CSV = os.path.join(ROOT, "outputs", "z0_DEMestimation", "z0_rounce_estadisticos.csv")
OUT_DIR     = SWEEP_DIR
OUT_CSV     = os.path.join(OUT_DIR, "tabla4_parametros_optimizados_vs_medidos.csv")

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

ORDER = ["4400_DC", "4500_DC", "4500_T", "4600_T", "4500_I", "4600_I"]
# Años hidrológicos 2023/24 y 2024/25 (D26.2), el PERIOD de parameters_sensibility.py
HY_PERIOD = ("2023-04-01 00:00", "2025-03-31 23:00")
# Sitio cuya k medida (HOBO) se usa en cada sitio de detrito (D19.6)
K_MEAS_FROM = {"4400_DC": "4400_DC", "4500_DC": "4500_DC",
               "4500_T": "4400_DC", "4600_T": "4400_DC"}


# %% 1. PARÁMETROS: OPTIMIZADOS, MEDIDOS Y RANGOS ACEPTABLES
k_stats = pd.read_csv(K_STATS_CSV)
k_stats["site"] = k_stats["site"].str.upper().str.replace("-", "_")
K_MEAS = k_stats.set_index("site")["mediana"]

z0_stats = pd.read_csv(Z0_STATS_CSV)
z0_stats["site"] = z0_stats["site"].str.replace("-", "_")
Z0_MEAS = z0_stats.set_index("site")["z0_median"]

sum_deb = pd.read_csv(os.path.join(SWEEP_DIR, "barrido_detrito_k_z0_resumen_por_sitio.csv"))
sum_ice = pd.read_csv(os.path.join(SWEEP_DIR, "barrido_hielo_z0_resumen_por_sitio.csv"))
SWEEP = pd.concat([sum_deb, sum_ice], ignore_index=True).set_index("site")

PARAMS = {}
for s in ORDER:
    cfg, sw = SITES[s], SWEEP.loc[s]
    is_ice = cfg["d"] == 0.0
    k_fixed = (not is_ice) and isinstance(sw.get("k_fijo_de"), str)
    PARAMS[s] = {
        "is_ice": is_ice,
        "k_opt": np.nan if is_ice else cfg["k_d"],
        "k_meas": np.nan if is_ice else float(K_MEAS[K_MEAS_FROM[s]]),
        "k_acc_min": np.nan if is_ice or k_fixed else sw["k_acc_min"],
        "k_acc_max": np.nan if is_ice or k_fixed else sw["k_acc_max"],
        "k_fijo_de": sw["k_fijo_de"] if k_fixed else "",
        "z0_opt": cfg["z_0_d"],
        "z0_meas": float(Z0_MEAS[s]),
        "z0_acc_min": sw["z0_acc_min"],
        "z0_acc_max": sw["z0_acc_max"],
        "opt_aceptable": bool(sw["opt_aceptable"]),
        "rmse_barrido": sw["rmse_opt"],
    }
    # Control: config.py debe tener el valor adoptado del barrido (D20.1)
    if abs(cfg["z_0_d"] / sw["z0_opt"] - 1) > 0.01 or (
            not is_ice and abs(cfg["k_d"] / sw["k_opt"] - 1) > 0.01):
        print(f"ATENCIÓN {s}: config.py no coincide con el barrido "
              f"(config k={cfg.get('k_d')}, z0={cfg['z_0_d']}; "
              f"barrido k={sw.get('k_opt')}, z0={sw['z0_opt']})")

print("Parámetros (opt = config.py; meas = medianas medidas):")
print(pd.DataFrame(PARAMS).T[["k_opt", "k_meas", "z0_opt", "z0_meas"]]
      .astype(float).round(4).to_string())


# %% 2. FUNCIONES: BALIZAS, FORZANTES, SIMULACIÓN, RELLENO Y EVALUACIÓN
STAKES = pd.read_excel(STAKES_XLSX)
STAKES['start_date'] = pd.to_datetime(STAKES['start_date'])
STAKES['end_date'] = pd.to_datetime(STAKES['end_date'])
STAKES['site_norm'] = STAKES['site'].str.replace(r'_C$', '', regex=True)


def stakes_of(site):
    """Lecturas de baliza de un sitio, ordenadas por fecha."""
    s = STAKES[STAKES['site_norm'] == site].sort_values('end_date')
    return s[['start_date', 'end_date', 'cum_ablation_mweq',
              'cum_ablation_err_mweq']].reset_index(drop=True)


def load_forcing(cfg, date_start, date_end):
    """
    Forzantes de un sitio entre dos fechas, como arreglos para la simulación,
    con el calendario diario y las marcas de día incompleto y de día con nieve
    que usa el relleno de vacíos.
    """
    data = pd.read_csv(os.path.join(INPUT_DIR, cfg["meteo_file"]),
                       na_values=['NaN', 'NA', 'null', '', ' ', 'nan', 'N/A'])
    data['date'] = pd.to_datetime(data['date'])
    data = data[(data['date'] >= date_start) & (data['date'] <= date_end)].copy()
    cal = pd.date_range(pd.Timestamp(date_start).normalize(),
                        pd.Timestamp(date_end).normalize(), freq='D')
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
            "nt": len(data), "cal": cal, "cal_np": cal.values,
            "gap_day": gap_day, "snowy_day": snowy_day}


def simulate_debris(F, cfg, k_d, z_0_d):
    """
    Fusión bajo detrito acumulada (m w.e.) en cada hora válida. El perfil de
    temperatura del detrito se reinicia después de un vacío de más de 3 h y
    bajo nieve; bajo nieve no hay fusión.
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
                float(F["r_ms"][t]), T_s_in, T_d_in, cfg["d"], z_a, z_0_d,
                k_d, cfg["rho_d"], cfg["c_d"], cfg["epsilon_d"], cfg["albedo_d"],
                range_, N, g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, float(F["p_a"][t]))
            cum += float(res[0])
            T_s_in = float(res[1])
            T_d_in = np.array(res[2], dtype=np.float64)
        cum_arr[t] = cum
    return cum_arr


def simulate_ice(F, cfg, z_0_d):
    """
    Ablación de hielo acumulada = fusión + sublimación - deposición (m w.e.),
    con la L del flujo (D11.1).
    """
    cum_arr = np.empty(F["nt"])
    cum = 0.0
    for t in range(F["nt"]):
        if F["snow"][t] != 1:
            res = CleanIceModel(
                timestep, float(F["Sdown"][t]), float(F["Ldown"][t]),
                float(F["T_a_C"][t]), float(F["u"][t]), float(F["q_a"][t]),
                float(F["r_ms"][t]), cfg["albedo_i"], cfg["epsilon_i"], z_0_d,
                g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, float(F["p_a"][t]), z_a)
            L_eff = L_s if float(res[1]) < T_f else L_v
            cum += float(res[0]) - float(res[6]) * timestep / L_eff / 1000.0
        cum_arr[t] = cum
    return cum_arr


def filled_daily_cum(F, cum_arr):
    """
    Ablación diaria acumulada rellenada (gapfill.py, D13.1): los días incompletos
    sin nieve toman la media de los días completos sin nieve en +-15 d.
    """
    daily = (pd.Series(np.diff(cum_arr, prepend=0.0), index=pd.DatetimeIndex(F["dates"]))
             .resample('D').sum().reindex(F["cal"], fill_value=0.0))
    fill = fill_daily_gaps(daily, F["gap_day"], ~F["snowy_day"]).to_numpy()
    return (daily.values + fill).cumsum()


def evaluate(F, cum_filled, stakes):
    """RMSE contra todas las lecturas de baliza."""
    resid = []
    for _, b in stakes.iterrows():
        idx = min(np.searchsorted(F["cal_np"], np.datetime64(b['end_date'].normalize()),
                                  side='left'), len(F["cal_np"]) - 1)
        resid.append(cum_filled[idx] - b['cum_ablation_mweq'])
    return float(np.sqrt(np.mean(np.square(resid))))


def simulate(F, cfg, p, case):
    """Ablación acumulada horaria con los parámetros opt o meas."""
    if p["is_ice"]:
        return simulate_ice(F, cfg, p[f"z0_{case}"])
    return simulate_debris(F, cfg, p[f"k_{case}"], p[f"z0_{case}"])


# %% 3. SIMULACIÓN OPT / MEAS POR SITIO
# RMSE: período de las balizas. Δabl: años hidrológicos (HY_PERIOD, D26.11).
rows = []
for s in ORDER:
    cfg, p = SITES[s], PARAMS[s]
    stakes = stakes_of(s)
    F = load_forcing(cfg, stakes['start_date'].min(),
                     stakes['end_date'].max() + pd.Timedelta(days=1))
    F_hy = load_forcing(cfg, *HY_PERIOD)
    out = {"site": s}
    for case in ("opt", "meas"):
        out[f"rmse_{case}"] = evaluate(F, filled_daily_cum(F, simulate(F, cfg, p, case)), stakes)
        out[f"abl_{case}"] = float(filled_daily_cum(F_hy, simulate(F_hy, cfg, p, case))[-1])
    out["delta_abl_pct"] = 100 * (out["abl_meas"] - out["abl_opt"]) / out["abl_opt"]
    rows.append(out)
    print(f"  {s}: RMSE opt {out['rmse_opt']:.3f} (barrido {p['rmse_barrido']:.3f}) | "
          f"RMSE meas {out['rmse_meas']:.3f} | ablación AH opt {out['abl_opt']:.3f} m w.e. | "
          f"Δabl {out['delta_abl_pct']:+.0f} %", flush=True)


# %% 4. TABLA 4
res = pd.DataFrame(rows).set_index("site")
tab = pd.DataFrame(PARAMS).T.drop(columns=["is_ice", "rmse_barrido"]).join(res)
tab.index.name = "site"
tab.to_csv(OUT_CSV)


def fmt_range(lo, hi, nd):
    return "–" if pd.isna(lo) else f"{lo:.{nd}f}–{hi:.{nd}f}"


def fmt(x, nd):
    return "–" if pd.isna(x) else f"{x:.{nd}f}"


table4 = pd.DataFrame({
    "Site": [s.replace("_", "-") for s in tab.index],
    "k_opt": [fmt(x, 2) for x in tab["k_opt"]],
    "k_meas": [fmt(x, 2) for x in tab["k_meas"]],
    "k range": [f"fixed ({r['k_fijo_de'].replace('_', '-')})" if r["k_fijo_de"]
                else fmt_range(r["k_acc_min"], r["k_acc_max"], 2) for _, r in tab.iterrows()],
    "z0_opt": [fmt(x, 3) for x in tab["z0_opt"]],
    "z0_meas": [fmt(x, 3) for x in tab["z0_meas"]],
    "z0 range": [fmt_range(r["z0_acc_min"], r["z0_acc_max"], 3) if r["opt_aceptable"]
                 else "no acceptable combination" for _, r in tab.iterrows()],
    "RMSE_opt": [fmt(x, 3) for x in tab["rmse_opt"]],
    "RMSE_meas": [fmt(x, 3) for x in tab["rmse_meas"]],
    "Δabl (%)": [f"{x:+.0f}" for x in tab["delta_abl_pct"]],
})
print("\nTabla 4 (formato del manuscrito):")
print(table4.to_string(index=False))
print(f"\nGuardado: {OUT_CSV}")
