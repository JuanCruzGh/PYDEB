# -*- coding: utf-8 -*-
"""
contrafacting_experiment_sublimation.py

Experimento contrafáctico del calor latente en el hielo descubierto (punto 24,
D24.1): ¿cuánto sobreestimaría la fusión un modelo que no represente la
sublimación y la evaporación?

Se corre CleanIceModel en 4500-I y 4600-I dos veces, con el mismo forzante y
los parámetros de config.py (D20.1):
  - referencia: modelo completo (LE según la fase, D11.1);
  - contrafáctico: LE = 0 en cada hora. La función Lat del módulo
    CleanIceModel se reemplaza por una que devuelve 0 solo durante la corrida,
    así que la temperatura superficial se vuelve a resolver y las horas frías
    que sin enfriamiento latente llegan a 0 °C pasan a fundir. No se modifica
    ningún archivo del modelo.
Como en DEBruncode.py, las horas con nieve no aportan ablación del hielo.

Cifras por sitio, por año hidrológico (abril a marzo; D26.2) y para los dos
años juntos (2023/24 y 2024/25, los completos que simula el modelo):
  - fusión con y sin LE y su cociente (factor de sobreestimación de la fusión);
  - sublimación neta = sublimación - deposición, con la L de la fase (D11.1);
  - ablación de referencia = fusión + sublimación neta; ablación sin LE = fusión
    sin LE; su cociente;
  - fracción de la sublimación neta en la ablación de referencia.
Los días incompletos se rellenan con gapfill.py (D13.1), cada serie por
separado, sobre los días sin nieve.

Control: la referencia tiene que reproducir DEBruncode.py (fusión del hielo y
sublimación neta hora por hora en outputs/pydeb_runs/outputs_<sitio>_*.csv).

Celdas
    0. Configuración: rutas, módulos del modelo, constantes y opciones.
    1. Funciones: forzantes, simulación con y sin LE y relleno.
    2. Corridas y control contra DEBruncode (~1 min).   -> CSV
    3. Tabla resumen (lee el CSV diario).               -> CSV

Salidas (outputs/contrafacting_experiment_sublimation/):
    contrafactico_LE_diario.csv    site, date, melt_LE, subl_net_LE, melt_noLE
                                   (m w.e. d-1, rellenadas)
    contrafactico_LE_resumen.csv   site, periodo, fusión, sublimación, ablación,
                                   cocientes y fracción de sublimación
"""

# %% 0. CONFIGURACIÓN
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del paquete
PYDEB_DIR = os.path.join(ROOT, "scripts", "PYDEB_rev1")
INPUT_DIR = os.path.join(ROOT, "datasets", "forcings_v2")
RUNS_DIR  = os.path.join(ROOT, "outputs", "pydeb_runs")          # DEBruncode.py
OUT_DIR   = os.path.join(ROOT, "outputs", "contrafacting_experiment_sublimation")
os.makedirs(OUT_DIR, exist_ok=True)
DAILY_CSV   = os.path.join(OUT_DIR, "contrafactico_LE_diario.csv")
SUMMARY_CSV = os.path.join(OUT_DIR, "contrafactico_LE_resumen.csv")

# Usar siempre los módulos de scripts/PYDEB_rev1 aunque la sesión tenga
# cargados otros con el mismo nombre.
if PYDEB_DIR in sys.path:
    sys.path.remove(PYDEB_DIR)
sys.path.insert(0, PYDEB_DIR)
for _m in ("config", "H", "Lat", "Lup", "P", "G", "DEBmodel", "CleanIceModel",
           "debristemp", "gapfill"):
    sys.modules.pop(_m, None)

import CleanIceModel as CIM                                 # noqa: E402
from config import CONSTANTS, MODEL, SITES                  # noqa: E402
from gapfill import GAP_MIN_HOURS_VALID, fill_daily_gaps    # noqa: E402

g     = CONSTANTS["g"];     k_vk  = CONSTANTS["k_vk"];  sigma = CONSTANTS["sigma"]
Rgas  = CONSTANTS["Rgas"];  Mair  = CONSTANTS["Mair"]
L_v   = CONSTANTS["L_v"];   L_f   = CONSTANTS["L_f"];   L_s   = CONSTANTS["L_s"]
rho_w = CONSTANTS["rho_w"]; c_w   = CONSTANTS["c_w"];   c_ad  = CONSTANTS["c_ad"]
rho_i = CONSTANTS["rho_i"]; T_f   = CONSTANTS["T_f"]
timestep = MODEL["timestep"]
z_a      = MODEL["z_a"]

CRITICAL_VARS = ['t_a_k', 'rh_a_per', 'u_ms', 'sdown_wm2', 'ldown_wm2', 'p_a_pa']

# Opciones
ICE_SITES     = ["4500_I", "4600_I"]
DATE_START    = pd.Timestamp("2023-02-22")       # período de DEBruncode.py
DATE_END      = pd.Timestamp("2026-02-28")
# Años hidrológicos (abril a marzo; D26.2), los dos completos del período simulado
HYDRO_YEARS   = {"2023/24": (pd.Timestamp("2023-04-01"), pd.Timestamp("2024-04-01")),
                 "2024/25": (pd.Timestamp("2024-04-01"), pd.Timestamp("2025-04-01"))}


# %% 1. FUNCIONES: FORZANTES, SIMULACIÓN CON Y SIN LE Y RELLENO
def load_forcing(cfg):
    """Forzantes del sitio en DATE_START-DATE_END (igual que sweep_parameters.py)."""
    data = pd.read_csv(os.path.join(INPUT_DIR, cfg["meteo_file"]),
                       na_values=['NaN', 'NA', 'null', '', ' ', 'nan', 'N/A'])
    data['date'] = pd.to_datetime(data['date'])
    data = data[(data['date'] >= DATE_START) & (data['date'] <= DATE_END)].copy()
    # Días con nieve del relleno: sobre todas las horas, antes de descartar las
    # que no tienen forzante (como DEBruncode.py y sweep_parameters.py)
    cal = pd.date_range(DATE_START, DATE_END, freq="D")
    snowy = (data.set_index('date')['snow_presence'].fillna(0).resample('D').mean()
             .reindex(cal).fillna(0) >= 0.5).to_numpy()
    data = data.dropna(subset=CRITICAL_VARS).reset_index(drop=True)
    data['r_mm'] = data['r_mm'].fillna(0.0)
    T_a_C = data['t_a_k'].to_numpy(float) - 273.15
    p_a = data['p_a_pa'].to_numpy(float)
    e_s = 610.8 * np.exp(17.27 * T_a_C / (237.3 + T_a_C))
    e_a = data['rh_a_per'].to_numpy(float) * e_s / 100.0
    return {"dates": pd.DatetimeIndex(data['date']), "T_a_C": T_a_C,
            "Sdown": data['sdown_wm2'].to_numpy(float),
            "Ldown": data['ldown_wm2'].to_numpy(float),
            "u": data['u_ms'].to_numpy(float),
            "q_a": 0.622 * e_a / (p_a - 0.378 * e_a),
            "r_ms": data['r_mm'].to_numpy(float) / (1000.0 * timestep),
            "p_a": p_a, "snow": data['snow_presence'].fillna(0).astype(int).to_numpy(),
            "nt": len(data), "snowy_day": snowy}


def simulate(F, cfg, latent=True):
    """
    Fusión y sublimación neta horarias del hielo (m w.e.). Con latent=False,
    Lat devuelve 0 en CleanIceModel durante la corrida (se restaura siempre).
    """
    melt, subl = np.zeros(F["nt"]), np.zeros(F["nt"])
    lat_orig = CIM.Lat
    if not latent:
        CIM.Lat = lambda *args, **kwargs: 0.0
    try:
        for t in range(F["nt"]):
            if F["snow"][t] == 1:
                continue
            res = CIM.CleanIceModel(
                timestep, float(F["Sdown"][t]), float(F["Ldown"][t]),
                float(F["T_a_C"][t]), float(F["u"][t]), float(F["q_a"][t]),
                float(F["r_ms"][t]), cfg["albedo_i"], cfg["epsilon_i"], cfg["z_0_d"],
                g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, float(F["p_a"][t]), z_a)
            melt[t] = float(res[0])
            L_eff = L_s if float(res[1]) < T_f else L_v
            subl[t] = -float(res[6]) * timestep / L_eff / 1000.0    # sublimación - deposición
    finally:
        CIM.Lat = lat_orig
    return melt, subl


def daily_filled(F, hourly):
    """Serie diaria rellenada (D13.1) en los días incompletos sin nieve."""
    cal = pd.date_range(DATE_START, DATE_END, freq="D")
    s = pd.Series(hourly, index=F["dates"])
    daily = s.resample("D").sum().reindex(cal, fill_value=0.0)
    n_hours = s.resample("D").count().reindex(cal, fill_value=0)
    fill = fill_daily_gaps(daily, (n_hours < GAP_MIN_HOURS_VALID).to_numpy(), ~F["snowy_day"])
    return daily + fill.to_numpy()


# %% 2. CORRIDAS Y CONTROL CONTRA DEBRUNCODE
t0 = time.time()
daily_rows = []
for site in ICE_SITES:
    cfg = SITES[site]
    F = load_forcing(cfg)
    melt_LE, subl_LE = simulate(F, cfg, latent=True)
    melt_no, subl_no = simulate(F, cfg, latent=False)
    assert np.allclose(subl_no, 0.0), "el contrafáctico tiene sublimación distinta de 0"

    # Control: la referencia reproduce DEBruncode hora por hora
    deb = pd.read_csv(sorted(glob.glob(os.path.join(RUNS_DIR, f"outputs_{site}_*.csv")))[0],
                      parse_dates=["Fecha"]).set_index("Fecha")
    deb = deb.reindex(F["dates"])
    d_melt = np.nanmax(np.abs(deb["IceMelt_m_we"].fillna(0).to_numpy() - melt_LE))
    d_subl = np.nanmax(np.abs((deb["Sublimation_m_we"].fillna(0) - deb["Deposition_m_we"].fillna(0))
                              .to_numpy() - subl_LE))
    print(f"  {site}: control vs DEBruncode, diferencia horaria máxima: fusión {d_melt:.2e}, "
          f"sublimación neta {d_subl:.2e} m w.e. | {(time.time() - t0) / 60:.1f} min", flush=True)

    daily_rows.append(pd.DataFrame({
        "site": site, "date": pd.date_range(DATE_START, DATE_END, freq="D"),
        "melt_LE": daily_filled(F, melt_LE), "subl_net_LE": daily_filled(F, subl_LE),
        "melt_noLE": daily_filled(F, melt_no)}))

pd.concat(daily_rows).to_csv(DAILY_CSV, index=False)
print(f"Guardado: {DAILY_CSV}")


# %% 3. TABLA RESUMEN
daily = pd.read_csv(DAILY_CSV, parse_dates=["date"])
periods = {"2023/24 y 2024/25": (HYDRO_YEARS["2023/24"][0], HYDRO_YEARS["2024/25"][1]),
           **HYDRO_YEARS}
rows = []
for site in ICE_SITES:
    for name, (a, b) in periods.items():
        d = daily[(daily["site"] == site) & (daily["date"] >= a) & (daily["date"] < b)]
        m, s, mn = d["melt_LE"].sum(), d["subl_net_LE"].sum(), d["melt_noLE"].sum()
        rows.append({"site": site, "periodo": name,
                     "fusion_LE": m, "sublimacion_neta_LE": s, "ablacion_LE": m + s,
                     "fusion_sin_LE": mn,
                     "factor_fusion": mn / m, "factor_ablacion": mn / (m + s),
                     "sublimacion_pct_ablacion": 100 * s / (m + s)})
SUMMARY = pd.DataFrame(rows)
SUMMARY.to_csv(SUMMARY_CSV, index=False)
print("Contrafáctico LE = 0 en el hielo descubierto (m w.e.; días rellenados, D13.1):")
print(SUMMARY.round(3).to_string(index=False))
print(f"Guardado: {SUMMARY_CSV}")
