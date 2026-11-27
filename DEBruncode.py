# -*- coding: utf-8 -*-
"""
DEBruncode.py
-------------
Punto de entrada de PYDEB (versión 1.0.1): corre los seis sitios de config.py
con los forzantes de datasets/forcings_v2/ y escribe en outputs/pydeb_runs/.

Régimen en cada hora
  snow_presence == 1  ->  CleanIceModel con los parámetros de la nieve (SNOW)
  d == 0              ->  CleanIceModel con los parámetros del hielo del sitio
  d  > 0              ->  DEBmodel con los parámetros del detrito del sitio

Decisiones incorporadas: L según la fase en la
sublimación y la deposición (D11.1); reinicio del perfil del detrito en cada
hora con nieve y después de vacíos de forzante de más de 3 h; relleno de
vacíos por régimen con gapfill.py y exportación de ablation_filled_<sitio>.csv
(D13.1).

Salidas por sitio: outputs_<sitio>_<período>.csv (serie horaria) y
ablation_filled_<sitio>.csv (ablación horaria rellenada); figura de control
plot_ALL_sites_cumulative_*.png. Nota: ablation_filled_<sitio>.csv se escribe
en la sección de la figura resumen (función gap_envelope), así que hay que
correr el script completo.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import sys

# Usar siempre los módulos de esta carpeta aunque la sesión tenga cargados
# otros con el mismo nombre.
PYDEB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR  = os.path.dirname(os.path.dirname(PYDEB_DIR))     # carpeta del paquete
if PYDEB_DIR in sys.path:
    sys.path.remove(PYDEB_DIR)
sys.path.insert(0, PYDEB_DIR)
for _m in ("config", "H", "Lat", "Lup", "P", "G", "DEBmodel",
           "CleanIceModel", "debristemp", "gapfill"):
    sys.modules.pop(_m, None)

from DEBmodel import DEBmodel
from CleanIceModel import CleanIceModel
from config import CONSTANTS, MODEL, SNOW, SITES
from gapfill import (GAP_MIN_HOURS_VALID, GAP_SNOW_FRAC, fill_daily_gaps,
                     days_without_typical, fill_to_hours)   # D13.1

# =============================================================================
# DATE RANGE (los seis sitios se simulan en el mismo período)
# =============================================================================
DATE_START = '2023-02-22'
DATE_END   = '2026-02-28'

# Derive a compact string used in filenames and plot titles
_ts  = pd.Timestamp(DATE_START)
_te  = pd.Timestamp(DATE_END)
yr_start   = _ts.year
yr_end     = _te.year
period_str = f"{yr_start}_{yr_end}" if yr_start != yr_end else str(yr_start)

# =============================================================================
# PATHS
# =============================================================================
INPUT_DIR   = os.path.join(ROOT_DIR, "datasets", "forcings_v2")
OUTPUT_DIR  = os.path.join(ROOT_DIR, "outputs", "pydeb_runs")
STAKES_XLSX = os.path.join(ROOT_DIR, "datasets", "ablation_stakes_v1.xlsx")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# UNPACK UNIVERSAL CONSTANTS  (from config.py)
# =============================================================================
g      = CONSTANTS["g"]
k_vk   = CONSTANTS["k_vk"]
sigma  = CONSTANTS["sigma"]
Rgas   = CONSTANTS["Rgas"]
Mair   = CONSTANTS["Mair"]
L_v    = CONSTANTS["L_v"]
L_f    = CONSTANTS["L_f"]
L_s    = CONSTANTS["L_s"]
rho_w  = CONSTANTS["rho_w"]
c_w    = CONSTANTS["c_w"]
c_ad   = CONSTANTS["c_ad"]
rho_i  = CONSTANTS["rho_i"]
T_f    = CONSTANTS["T_f"]

# =============================================================================
# UNPACK MODEL SETTINGS  (from config.py)
# =============================================================================
timestep = MODEL["timestep"]
z_a      = MODEL["z_a"]
range_   = MODEL["range_"]
N        = MODEL["N"]
if N < 10:
    N = 10

# =============================================================================
# UNPACK SNOW PARAMETERS  (from config.py)
# =============================================================================
z_0_s     = SNOW["z_0_s"]
albedo_s  = SNOW["albedo_s"]
epsilon_s = SNOW["epsilon_s"]

# =============================================================================
# CRITICAL MET COLUMNS (used for dropna — non-critical cols handled below)
# =============================================================================
CRITICAL_VARS = [
    't_a_k',      # air temperature (K)
    'rh_a_per',   # relative humidity of air (%)
    'u_ms',       # wind speed (m/s)
    'sdown_wm2',  # downwelling shortwave (W/m²)
    'ldown_wm2',  # downwelling longwave  (W/m²)
    'p_a_pa',     # atmospheric pressure  (Pa)
]

# =============================================================================
# STORAGE FOR SUMMARY PLOT (cumulative melt per site)
# =============================================================================
summary = {}   # site_name → {"dates": ..., "cum_total": ...}

# =============================================================================
# MAIN LOOP OVER SITES
# =============================================================================
for site_name, site_cfg in SITES.items():

    print(f"\n{'='*60}")
    print(f"  Processing site: {site_name}  ({period_str})")
    print(f"{'='*60}")

    # -------------------------------------------------------------------------
    # 1. LOAD & PREPARE DATA
    # -------------------------------------------------------------------------
    meteo_path = os.path.join(INPUT_DIR, site_cfg["meteo_file"])
    data = pd.read_csv(meteo_path, na_values=['NaN', 'NA', 'null', '', ' ', 'nan', 'N/A'])

    # Parse datetime — let pandas infer format to be robust
    data['date'] = pd.to_datetime(data['date'])

    # Apply date range filter (inclusive on both ends)
    mask = (data['date'] >= DATE_START) & (data['date'] <= DATE_END)
    data = data[mask].copy()

    # dropna solo en las variables meteorológicas críticas
    missing_critical = [c for c in CRITICAL_VARS if c not in data.columns]
    if missing_critical:
        print(f"  ERROR: Critical columns missing from CSV: {missing_critical}")
        print(f"  Skipping site {site_name}.")
        continue

    data = data.dropna(subset=CRITICAL_VARS).reset_index(drop=True)

    # Fill non-critical columns with safe defaults
    if 'r_mm' in data.columns:
        data['r_mm'] = data['r_mm'].fillna(0.0)
    else:
        data['r_mm'] = 0.0

    if 'snow_presence' in data.columns:
        data['snow_presence'] = data['snow_presence'].fillna(0).astype(int)
    else:
        data['snow_presence'] = 0

    if 'rh_sfc_per' in data.columns:
        # Cap at 100 % and fill gaps with saturation (conservative assumption)
        data['rh_sfc_per'] = data['rh_sfc_per'].clip(upper=100.0).fillna(100.0)
    else:
        data['rh_sfc_per'] = None

    dates = data['date'].values   # numpy datetime64 array
    nt    = len(data)

    if nt == 0:
        print(f"  WARNING: No valid data for {site_name} in {period_str}. Skipping.")
        continue

    print(f"  Loaded {nt} valid timesteps.")

    # -------------------------------------------------------------------------
    # 2. IDENTIFY SITE TYPE
    # -------------------------------------------------------------------------
    d_config    = float(site_cfg["d"])
    is_ice_site = (d_config == 0.0)

    # -------------------------------------------------------------------------
    # 3. UNPACK SITE-SPECIFIC PARAMETERS
    # -------------------------------------------------------------------------
    z_0_d = float(site_cfg["z_0_d"])

    if is_ice_site:
        epsilon_i = float(site_cfg["epsilon_i"])
        albedo_i  = float(site_cfg["albedo_i"])
        # Debris params not applicable — set to NaN to catch accidental use
        k_d = c_d = rho_d = epsilon_d = albedo_d = np.nan
    else:
        k_d       = float(site_cfg["k_d"])
        rho_d     = float(site_cfg["rho_d"])
        c_d       = float(site_cfg["c_d"])
        epsilon_d = float(site_cfg["epsilon_d"])
        albedo_d  = float(site_cfg["albedo_d"])
        epsilon_i = albedo_i = np.nan

    # -------------------------------------------------------------------------
    # 4. INITIALISE OUTPUT ARRAYS
    # -------------------------------------------------------------------------
    snowmelt_array    = np.zeros(nt)
    debmelt_array     = np.zeros(nt)
    icemelt_array     = np.zeros(nt)
    totalmelt_array   = np.zeros(nt)
    T_s_array         = np.full(nt, np.nan)
    T_d_matrix        = np.full((nt, N - 1), np.nan)

    # --- Diagnóstico completo de flujos (todas las ramas) --------------------
    Snet_array    = np.full(nt, np.nan)   # SW neta
    Ldown_array   = np.full(nt, np.nan)   # LW entrante (pass-through forzante)
    Lup_array     = np.full(nt, np.nan)   # LW saliente
    H_array       = np.full(nt, np.nan)   # calor sensible (QH)
    LE_array      = np.full(nt, np.nan)   # calor latente  (QL)
    P_array       = np.full(nt, np.nan)   # flujo de calor por lluvia
    QC_array      = np.full(nt, np.nan)   # conductivo en superficie (solo detrito)
    totflux_array = np.full(nt, np.nan)   # hielo/nieve: flujo total a T_s convergida
                                          # detrito: residuo de cierre (~0, control)
    regime_array  = np.empty(nt, dtype=object)   # 'snow' / 'ice' / 'debris'

    sublimation_array = np.zeros(nt)
    deposition_array  = np.zeros(nt)
    sublimation_mwe_array      = np.zeros(nt)   # masa sublimada de HIELO (m w.e./h)
    snow_sublimation_mwe_array = np.zeros(nt)   # masa sublimada de NIEVE (m w.e./h)
    deposition_mwe_array       = np.zeros(nt)   # masa depositada sobre HIELO (m w.e./h)
    snow_deposition_mwe_array  = np.zeros(nt)   # masa depositada sobre NIEVE (m w.e./h)

    # -------------------------------------------------------------------------
    # 5. INITIAL CONDITIONS
    # -------------------------------------------------------------------------
    # t_a_k está en K: se pasa a °C
    T_a_first_C = float(data['t_a_k'].iloc[0]) - 273.15

    if is_ice_site:
        # Ice surface is assumed to start at melting point
        T_s_in = T_f
    else:
        # Debris surface starts at first air temperature (°C)
        T_s_in = T_a_first_C

    # Linear temperature profile from surface to ice–debris interface (T_f)
    T_d_in = np.linspace(T_s_in, T_f, N, dtype=np.float64)[:-1]  # shape (N-1,)

    # -------------------------------------------------------------------------
    # 6. TIME LOOP
    # -------------------------------------------------------------------------
    for t in range(nt):

        # K -> °C
        T_a_K  = float(data['t_a_k'].iloc[t])
        T_a_C  = T_a_K - 273.15   # used in Magnus-Tetens and passed to models

        # ------------------------------------------------------------------
        # RESET THERMAL PROFILE AFTER LARGE TEMPORAL GAPS
        # ------------------------------------------------------------------
        # The DEB model assumes approximately continuous forcing.
        # Large temporal gaps (days) can leave the propagated debris
        # temperature profile physically inconsistent with the new forcing.
        #
        # After a large gap, reinitialize:
        #   - surface temperature
        #   - internal debris temperature profile
        #
        # Small gaps (<= 3 h) were already interpolated previously.
        # ------------------------------------------------------------------

        if t > 0:

            dt_hours = (
                pd.Timestamp(dates[t]) -
                pd.Timestamp(dates[t - 1])
            ).total_seconds() / 3600.0

            if dt_hours > 3:

                # Reinitialize surface temperature
                T_s_in = T_a_C

                # Reinitialize debris thermal profile
                T_d_in = np.linspace(
                    T_s_in,
                    T_f,
                    N,
                    dtype=np.float64
                )[:-1]

        Sdown  = float(data['sdown_wm2'].iloc[t])
        Ldown  = float(data['ldown_wm2'].iloc[t])
        u      = float(data['u_ms'].iloc[t])
        RH_a   = float(data['rh_a_per'].iloc[t])
        RH_sfc = float(data['rh_sfc_per'].iloc[t])   # already capped at 100
        r      = float(data['r_mm'].iloc[t]) / (1000.0 * timestep)   # mm/hr → m/s
        # D10.1 (detrito húmedo con lluvia) se aplica dentro de DEBmodel.
        p_a    = float(data['p_a_pa'].iloc[t])

        # Humedad específica (Magnus-Tetens, T en °C)
        e_s = float(610.8 * np.exp(17.27 * T_a_C / (237.3 + T_a_C)))
        e_a = float(RH_a * e_s / 100.0)
        q_a = float(0.622 * e_a / (p_a - 0.378 * e_a))

        # Ensure T_d_in is a clean float64 array
        T_d_in = np.array(T_d_in, dtype=np.float64)
        T_s_in = float(T_s_in)

        # ------------------------------------------------------------------
        # BRANCH 1: Snow present → CleanIceModel with SNOW parameters
        # CleanIceModel return order (9 values, verificado en CleanIceModel.py):
        #   (melt, T_s, Snet, Ldown, Lup, H, LE, P, totflux)
        #   index:   0    1    2     3    4   5   6  7     8
        # ------------------------------------------------------------------
        if int(data['snow_presence'].iloc[t]) == 1:

            snow_results = CleanIceModel(
                timestep, Sdown, Ldown, T_a_C, u, q_a, r,
                albedo_s, epsilon_s, z_0_s,
                g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, p_a, z_a,
                L_s=L_s                                   # D11.1: L según fase
            )

            snowmelt_array[t]  = float(snow_results[0])
            totalmelt_array[t] = snowmelt_array[t]

            Snet_array[t]    = float(snow_results[2])
            Ldown_array[t]   = float(snow_results[3])
            Lup_array[t]     = float(snow_results[4])
            H_array[t]       = float(snow_results[5])
            LE_out           = float(snow_results[6])
            LE_array[t]      = LE_out
            P_array[t]       = float(snow_results[7])
            totflux_array[t] = float(snow_results[8])
            regime_array[t]  = 'snow'
            
            T_s_snow = float(snow_results[1])

            # LE < 0: vapour leaves surface → sublimation/evaporation (mass loss)
            # LE > 0: vapour onto surface  → deposition/condensation (mass gain)

            # Misma L que en el flujo (D11.1): L_s bajo el punto de fusión, L_v en fusión
            L_eff = L_s if T_s_snow < T_f else L_v
            if LE_out < 0:
                sublimation_array[t] = abs(LE_out)
                snow_sublimation_mwe_array[t] = (-LE_out) * timestep / L_eff / 1000.0
            elif LE_out > 0:
                deposition_array[t]  = LE_out
                snow_deposition_mwe_array[t] = LE_out * timestep / L_eff / 1000.0

            # Snow covers the debris — reset surface and profile
            T_s_in = T_a_C
            T_d_in = np.linspace(T_s_in, T_f, N, dtype=np.float64)[:-1]

            # Surface and internal temperatures undefined under snow
            T_s_array[t]     = np.nan
            T_d_matrix[t, :] = np.nan

        # ------------------------------------------------------------------
        # BRANCH 2: No snow, clean-ice site → CleanIceModel with ICE params
        # ------------------------------------------------------------------
        elif is_ice_site:

            ice_results = CleanIceModel(
                timestep, Sdown, Ldown, T_a_C, u, q_a, r,
                albedo_i, epsilon_i, z_0_d,
                g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, p_a, z_a,
                L_s=L_s                                   # D11.1: L según fase
            )

            icemelt_array[t]   = float(ice_results[0])
            totalmelt_array[t] = icemelt_array[t]

            Snet_array[t]    = float(ice_results[2])
            Ldown_array[t]   = float(ice_results[3])
            Lup_array[t]     = float(ice_results[4])
            H_array[t]       = float(ice_results[5])
            LE_out           = float(ice_results[6])
            LE_array[t]      = LE_out
            P_array[t]       = float(ice_results[7])
            totflux_array[t] = float(ice_results[8])
            regime_array[t]  = 'ice'
            
            T_s_real = float(ice_results[1])   # T_s convergida (puede ser <0°C)

            # LE < 0: vapour leaves surface → sublimation/evaporation (mass loss)
            # LE > 0: vapour onto surface  → deposition/condensation (mass gain)
            # Misma L que en el flujo (D11.1): L_s bajo el punto de fusión, L_v en fusión
            L_eff = L_s if T_s_real < T_f else L_v
            if LE_out < 0:
                sublimation_array[t] = abs(LE_out)
                # kg/m2 == mm w.e.; /1000 -> m w.e.
                sublimation_mwe_array[t] = (-LE_out) * timestep / L_eff / 1000.0
            elif LE_out > 0:
                deposition_array[t]  = LE_out
                deposition_mwe_array[t] = LE_out * timestep / L_eff / 1000.0

            # T_d_in reset each step: bare ice has no debris thermal mass
            # to carry forward.
            T_s_in           = T_f
            T_d_in           = np.linspace(T_s_in, T_f, N, dtype=np.float64)[:-1]
            # DIAGNÓSTICO: guardamos la T_s REAL convergida (puede ser < 0 °C
            # de noche desde FIX #A), no T_f fijo. Clave para auditar QH.
            T_s_array[t]     = float(ice_results[1])
            T_d_matrix[t, :] = np.full(N - 1, T_f)

        # ------------------------------------------------------------------
        # BRANCH 3: No snow, debris-covered site → DEBmodel
        # DEBmodel return order (9 values, verificado en DEBmodel.py):
        #   (melt, T_s_out, T_d_out, Snet, Lup, G, H, LE, P)
        #   index:   0      1        2      3     4    5  6  7   8
        # ------------------------------------------------------------------
        else:

            results = DEBmodel(
                timestep, Sdown, Ldown, T_a_C, u, q_a, RH_sfc, r,
                T_s_in, T_d_in, d_config, z_a, z_0_d,
                k_d, rho_d, c_d, epsilon_d, albedo_d, range_, N,
                g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, p_a
            )

            melt_t  = float(results[0])
            T_s_out = float(results[1])
            T_d_out = np.array(results[2], dtype=np.float64)

            Snet_array[t]  = float(results[3])
            Ldown_array[t] = Ldown                    # pass-through del forzante
            Lup_array[t]   = float(results[4])
            QC_array[t]    = float(results[5])
            H_array[t]     = float(results[6])
            LE_out         = float(results[7])
            LE_array[t]    = LE_out
            P_array[t]     = float(results[8])
            # Residuo de cierre del balance en superficie (debería ser ~0;
            # si no lo es, el Newton-Raphson no convergió bien ese paso)
            totflux_array[t] = (Snet_array[t] + Ldown + Lup_array[t] +
                                QC_array[t] + H_array[t] + LE_out + P_array[t])
            regime_array[t]  = 'debris'

            debmelt_array[t]   = melt_t
            totalmelt_array[t] = melt_t

            # LE < 0: vapour leaves surface → sublimation/evaporation (mass loss)
            # LE > 0: vapour onto surface  → deposition/condensation (mass gain)
            if LE_out < 0:
                sublimation_array[t] = abs(LE_out)
            elif LE_out > 0:
                deposition_array[t]  = LE_out

            T_s_array[t]     = T_s_out
            T_d_matrix[t, :] = T_d_out

            # Carry forward for next timestep
            T_s_in = T_s_out
            T_d_in = T_d_out
            
    
    # -------------------------------------------------------------------------
    # 7. EXPORT RESULTS
    # -------------------------------------------------------------------------
    # Energía de fusión equivalente al melt del timestep (W m-2) — comparable
    # entre ramas: en hielo ≈ totflux de las horas de fusión; en detrito ≈ G_i
    # en la base del detrito (recorta los G_i < 0 igual que el melt).
    Qmelt_array = totalmelt_array * rho_w * L_f / timestep

    tbl_base = pd.DataFrame({
        'Fecha'            : pd.to_datetime(dates),
        'regime'           : regime_array,
        'TotalMelt_m_we'   : totalmelt_array,
        'SnowMelt_m_we'    : snowmelt_array,
        'DebrisMelt_m_we'  : debmelt_array,
        'IceMelt_m_we'     : icemelt_array,
        'T_s_surface_C'    : T_s_array,
        'Snet_W_m2'        : Snet_array,
        'Ldown_W_m2'       : Ldown_array,
        'Lup_W_m2'         : Lup_array,
        'H_W_m2'           : H_array,
        'LE_W_m2'          : LE_array,
        'P_W_m2'           : P_array,
        'QC_W_m2'          : QC_array,
        'TotFlux_W_m2'     : totflux_array,
        'Qmelt_W_m2'       : Qmelt_array,
        'Sublimation_W_m2' : sublimation_array,
        'Sublimation_m_we'     : sublimation_mwe_array,       # solo hielo
        'SnowSublimation_m_we' : snow_sublimation_mwe_array,  # solo nieve
        'Deposition_m_we'      : deposition_mwe_array,        # solo hielo
        'SnowDeposition_m_we'  : snow_deposition_mwe_array,   # solo nieve
        'Deposition_W_m2'  : deposition_array,
    })

    # Columnas T_d solo en los sitios con detrito
    if not is_ice_site:
        td_names = [f'T_d_{i+1}' for i in range(N - 1)]
        tbl_td   = pd.DataFrame(T_d_matrix, columns=td_names)
        results_table = pd.concat([tbl_base, tbl_td], axis=1)
    else:
        results_table = tbl_base

    # Nombre del archivo según DATE_START / DATE_END
    out_csv = os.path.join(OUTPUT_DIR, f'outputs_{site_name}_{period_str}.csv')
    results_table.to_csv(out_csv, index=False)
    print(f"  Results saved → {out_csv}")

    # -------------------------------------------------------------------------
    # 8. PER-SITE PLOT: hourly melt + cumulative total melt
    # -------------------------------------------------------------------------

    # --- Journal of Glaciology double-column figure settings ---
    plt.rcParams.update({
        'font.size'       : 9,
        'axes.titlesize'  : 10,
        'axes.labelsize'  : 9,
        'xtick.labelsize' : 8,
        'ytick.labelsize' : 8,
        'legend.fontsize' : 8,
    })

    plot_dates = pd.to_datetime(dates)
    cum_total  = np.cumsum(totalmelt_array)

    if is_ice_site:
        # Ablación del hielo = fusión + sublimación - deposición (D11.1)
        hourly_series = icemelt_array + sublimation_mwe_array - deposition_mwe_array
        hourly_label  = 'Ice ablation: melt + subl - dep (m w.e./h)'
        hourly_color  = 'steelblue'
    else:
        hourly_series = debmelt_array
        hourly_label  = 'Debris melt (m w.e./h)'
        hourly_color  = 'brown'
   
    summary[site_name] = {
    "dates"    : plot_dates,
    "cum_main" : np.cumsum(hourly_series),
    "cum_snow" : np.cumsum(snowmelt_array),
    "cum_melt_only" : np.cumsum(icemelt_array if is_ice_site else debmelt_array),
    "cum_subl"      : np.cumsum(sublimation_mwe_array) if is_ice_site else None,   

    # --- site parameters from config ---
    "is_ice_site" : is_ice_site,
    "z_0_d"       : z_0_d,

    # debris sites
    "albedo_d"    : albedo_d if not is_ice_site else np.nan,
    "k_d"         : k_d if not is_ice_site else np.nan,
    "rho_d" : rho_d if not is_ice_site else np.nan, 

    # ice sites
    "albedo_i"    : albedo_i if is_ice_site else np.nan,
}


# =============================================================================
# SUMMARY PLOT: cumulative melt for all sites
# =============================================================================
if summary:
    print("\nGenerating summary plot …")

    # --- Journal of Glaciology double-column figure settings ---
    plt.rcParams.update({
        'font.size'       : 9,
        'axes.titlesize'  : 10,
        'axes.labelsize'  : 9,
        'xtick.labelsize' : 8,
        'ytick.labelsize' : 8,
        'legend.fontsize' : 8,
    })

    PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c',
               '#d62728', '#9467bd', '#8c564b']

    stakes_df = pd.read_excel(STAKES_XLSX)

    stakes_df['end_date']  = pd.to_datetime(stakes_df['end_date'])
    stakes_df['site_norm'] = stakes_df['site'].str.replace(
        r'_C$', '', regex=True
    )


    # ---------------------------------------------------------------------
    # RELLENO DE VACÍOS (D13.1): banda entre la ablación sin relleno y la
    # rellenada; exporta ablation_filled_<sitio>.csv
    # ---------------------------------------------------------------------
    def gap_envelope(dates, cum_main, site_name, cum_snow=None):
        """
        Relleno de vacíos de forzante (D13.1, gapfill.py).
        Superficie (hielo o detrito): días incompletos sin nieve, con la media
        de los días completos sin nieve en +-15 d. Nieve: días incompletos con
        nieve, fusión potencial con la media de los días completos con nieve.
        Devuelve el calendario diario, la ablación acumulada sin relleno y la
        rellenada (estimación central). Exporta la serie horaria con las horas
        y días rellenados marcados.
        """
        idx_valid = pd.DatetimeIndex(dates)
        cal = pd.date_range(pd.Timestamp(DATE_START).normalize(),
                            pd.Timestamp(DATE_END).normalize(), freq='D')
        hours = pd.date_range(cal[0], cal[-1] + pd.Timedelta(hours=23), freq='h')
        abl_h = pd.Series(np.diff(np.asarray(cum_main), prepend=0.0), index=idx_valid)
        daily = abl_h.resample('D').sum().reindex(cal, fill_value=0.0)
        hours_valid = abl_h.resample('D').count().reindex(cal, fill_value=0)
        gap_day = (hours_valid < GAP_MIN_HOURS_VALID).to_numpy()
        met_env = pd.read_csv(
            os.path.join(INPUT_DIR, f"met_data_{site_name}.csv"),
            parse_dates=['date']).set_index('date')
        snowy_day = (met_env['snow_presence'].fillna(0).resample('D').mean()
                     .reindex(cal).fillna(0) >= GAP_SNOW_FRAC).to_numpy()
        fill_abl = fill_daily_gaps(daily, gap_day, ~snowy_day)
        n_no_typ = int(days_without_typical(daily, gap_day, ~snowy_day).sum())
        if cum_snow is None:
            snow_h = pd.Series(0.0, index=idx_valid)
        else:
            snow_h = pd.Series(np.diff(np.asarray(cum_snow), prepend=0.0), index=idx_valid)
        daily_snow = snow_h.resample('D').sum().reindex(cal, fill_value=0.0)
        fill_snow = fill_daily_gaps(daily_snow, gap_day, snowy_day)
        n_no_typ += int(days_without_typical(daily_snow, gap_day, snowy_day).sum())
        fill_abl_h, missing = fill_to_hours(fill_abl, idx_valid, hours)
        fill_snow_h, _ = fill_to_hours(fill_snow, idx_valid, hours)
        filled_day = ((fill_abl + fill_snow) > 0).reindex(hours.normalize()).to_numpy()
        out = pd.DataFrame({
            'Fecha'               : hours,
            'ablation_model_m_we' : abl_h.reindex(hours).to_numpy(),
            'ablation_fill_m_we'  : fill_abl_h.to_numpy(),
            'snowmelt_model_m_we' : snow_h.reindex(hours).to_numpy(),
            'snowmelt_fill_m_we'  : fill_snow_h.to_numpy(),
            'filled_hour'         : (missing.to_numpy() & filled_day).astype(int),
            'filled_day'          : filled_day.astype(int),
        })
        out['ablation_m_we'] = out['ablation_model_m_we'].fillna(0.0) + out['ablation_fill_m_we']
        out['snowmelt_m_we'] = out['snowmelt_model_m_we'].fillna(0.0) + out['snowmelt_fill_m_we']
        out.to_csv(os.path.join(OUTPUT_DIR, f"ablation_filled_{site_name}.csv"), index=False)
        cum_min = daily.cumsum().to_numpy()
        cum_filled = (daily + fill_abl).cumsum().to_numpy()
        print(f"    [{site_name}] relleno: {int((fill_abl > 0).sum())} días de superficie "
              f"(+{fill_abl.sum():.3f} m w.e.), {int((fill_snow > 0).sum())} días de nieve "
              f"(+{fill_snow.sum():.3f} m w.e. potencial), {n_no_typ} días sin típico")
        return cal, cum_min, cum_filled

    fig, ax = plt.subplots(figsize=(6.85, 3.5))

    # ---------------------------------------------------------------------
    # TEXT BLOCK WITH SITE PARAMETERIZATION
    # ---------------------------------------------------------------------
    text_lines = []

    for (site_name, s_data), color in zip(summary.items(), PALETTE):

        ax.plot(
            s_data["dates"],
            s_data["cum_main"],
            label=f'{site_name} model',
            color=color,
            linewidth=1.5,
            linestyle='-',
            alpha=0.5
        )
        
        # --- Relleno de vacíos (D13.1): banda entre sin relleno y rellenada;
        #     la serie rellenada (borde superior) es la estimación central ---
        cal_env, cum_min_env, cum_max_env = gap_envelope(
            s_data["dates"], s_data["cum_main"], site_name,
            cum_snow=s_data["cum_snow"]
        )
        ax.fill_between(
            cal_env, cum_min_env, cum_max_env,
            color=color, alpha=0.25, linewidth=0, zorder=2,
            label=f'{site_name} relleno de vacíos'
        )
        # Borde superior del abanico con el mismo estilo que la serie
        ax.plot(
            cal_env, cum_max_env,
            color=color, linewidth=1.5, linestyle='-', alpha=0.5,
            zorder=3
        )

        site_stakes = stakes_df[
            stakes_df['site_norm'] == site_name
        ].copy()

        if not site_stakes.empty:

            # Barra de error +- err en todas las lecturas, también en las
            # balizas perdidas: el valor medido ya considera la pérdida (D19.1).
            err  = site_stakes['cum_ablation_err_mweq'].to_numpy(dtype=float)
            yerr = np.vstack([err, err])

            ax.errorbar(
                site_stakes['end_date'],
                site_stakes['cum_ablation_mweq'],
                yerr=yerr,
                fmt='o',
                color=color,
                ecolor=color,
                elinewidth=1.0,
                capsize=3,
                markersize=5,
                label=f'{site_name} stakes',
                zorder=5
            )

        # -----------------------------------------------------------------
        # PARAMETER TEXT
        # -----------------------------------------------------------------
        if s_data["is_ice_site"]:

            txt = (
                f'{site_name}: '
                f'albedo_i={s_data["albedo_i"]:.2f}, '
                f'z_0_d={s_data["z_0_d"]:.4f}'
            )

        else:

            txt = (
                f'{site_name}: '
                f'albedo_d={s_data["albedo_d"]:.2f}, '
                f'z_0_d={s_data["z_0_d"]:.4f}, '
                f'k_d={s_data["k_d"]:.2f} '
                f'rho_d ={s_data["rho_d"]:.2f}'
            )

        text_lines.append(txt)

    # ---------------------------------------------------------------------
    # AXES
    # ---------------------------------------------------------------------
    ax.set_xlabel('Fecha')
    ax.set_ylabel('Cumulative ablation (m w.e.)')
    ax.set_ylim(bottom=0)

    ax.set_title(
        f'Ablación acumulada  |  '
        f'Horcones Superior {period_str.replace("_", "–")}'
    )

    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.autofmt_xdate()


    ax.grid(False)

    # ---------------------------------------------------------------------
    # ADD PARAMETERIZATION TEXT
    # ---------------------------------------------------------------------
    textstr = '\n'.join(text_lines)

    ax.text(
        0.015,
        0.95,
        textstr,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment='top',
        bbox=dict(
            boxstyle='round',
            facecolor='white',
            alpha=0.3
        )
    )

    plt.tight_layout()

    # ---------------------------------------------------------------------
    # DYNAMIC FILENAME INCLUDING SITE NAMES
    # ---------------------------------------------------------------------
    site_suffix = "_".join(summary.keys())

    summary_fig_path = os.path.join(
        OUTPUT_DIR,
        f'plot_ALL_sites_cumulative_{period_str}_{site_suffix}.png'
    )

    plt.savefig(
        summary_fig_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()
    plt.close()

    print(f"Summary plot saved → {summary_fig_path}")

else:
    print("\nNo sites produced output — summary plot skipped.")

print("\nAll sites processed successfully.")