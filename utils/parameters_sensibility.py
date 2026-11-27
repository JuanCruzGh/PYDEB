# -*- coding: utf-8 -*-
"""
parameters_sensibility.py

Sensibilidad de la ablación total simulada a z0 y a k, variando un parámetro
por vez (el resto, el de config.py). Da los datos de la Fig. 6 del manuscrito,
que dibuja plots_main_manuscript.py.

Experimento
  - Período fijo PERIOD: años hidrológicos 2023/24 y 2024/25 (2023-04-01 a
    2025-03-31, abril a marzo; D26.2), los dos completos que simula el modelo.
  - Ablación total = suma de la ablación diaria rellenada en los días con
    vacíos de forzante (gapfill.py, D13.1).
  - z0: grilla logarítmica Z0_GRID (0.001-1 m) en los seis sitios.
    Detrito: fusión bajo detrito (DEBmodel). Hielo: fusión + sublimación neta
    con la L del flujo (CleanIceModel, D11.1).
  - k: grilla lineal K_GRID (0.3-3.0 W m-1 K-1) en los cuatro sitios con
    detrito.
  - Simulación y relleno idénticos a sweep_parameters.py.

Valores de referencia (se leen, no se escriben a mano)
  - Optimizados: config.py congelado (D20.1).
  - z0 medido: mediana y P5-P95 de la microtopografía del DEM de dron de
    feb-2024 (Rounce et al., 2015), z0_rounce_estadisticos.csv
    (z0_DEMestimation.py).
  - k medido: mediana de los HOBO (Horton et al., 1983),
    thermal_conductivity_k_estadisticos.csv (thermal_conductivity.py). Solo
    hay medición en 4400-DC y 4500-DC.
  - Rango medido (P10-P90): sweep_parameters_range.csv (D16.1), con
    sweep_ranges.py.

Celdas
    0. Configuración: rutas, módulos del modelo, constantes y opciones.
    1. Valores de referencia: optimizados, medidos y rangos.
    2. Funciones: forzantes, simulación y ablación total.
    3. Barrido de z0 (6 sitios; ~15 min)  -> sensibilidad_z0_datos.csv
    4. Barrido de k (4 sitios; ~10 min)   -> sensibilidad_k_datos.csv
    5. Resumen: Δabl medido vs optimizado, rango y elasticidad
       (lee los CSV de 3 y 4)          -> sensibilidad_resumen.csv
    6. Figuras de control de z0 y de k (leen los CSV de 3 y 4).
Las celdas 5 y 6 se pueden volver a correr sin simular.

Salidas (outputs/parameters_sensibility/):
    sensibilidad_z0_datos.csv      índice z0, una columna por sitio (m w.e.)
    sensibilidad_k_datos.csv       índice k, una columna por sitio con detrito
    sensibilidad_resumen.csv       resumen por sitio y parámetro
    fig_sensibilidad_z0.png/.pdf   control: ablación total vs z0
    fig_sensibilidad_k.png/.pdf    control: ablación total vs k
"""

# %% 0. CONFIGURACIÓN
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del paquete
SCRIPTS_DIR  = os.path.join(ROOT, "scripts")
PYDEB_DIR    = os.path.join(SCRIPTS_DIR, "PYDEB_rev1")
INPUT_DIR    = os.path.join(ROOT, "datasets", "forcings_v2")
K_STATS_CSV  = os.path.join(ROOT, "outputs", "thermal_conductivity",
                            "thermal_conductivity_k_estadisticos.csv")
Z0_STATS_CSV = os.path.join(ROOT, "outputs", "z0_DEMestimation", "z0_rounce_estadisticos.csv")
OUT_DIR      = os.path.join(ROOT, "outputs", "parameters_sensibility")
os.makedirs(OUT_DIR, exist_ok=True)
Z0_CSV  = os.path.join(OUT_DIR, "sensibilidad_z0_datos.csv")
K_CSV   = os.path.join(OUT_DIR, "sensibilidad_k_datos.csv")
SUM_CSV = os.path.join(OUT_DIR, "sensibilidad_resumen.csv")

# Usar siempre los módulos de scripts/PYDEB_rev1 aunque la sesión tenga
# cargados otros con el mismo nombre. sweep_ranges.py está en scripts/.
for _d in (SCRIPTS_DIR, PYDEB_DIR):
    if _d in sys.path:
        sys.path.remove(_d)
    sys.path.insert(0, _d)
for _m in ("config", "H", "Lat", "Lup", "P", "G", "DEBmodel", "CleanIceModel",
           "debristemp", "gapfill", "sweep_ranges"):
    sys.modules.pop(_m, None)

from CleanIceModel import CleanIceModel                     # noqa: E402
from config import CONSTANTS, MODEL, SITES                  # noqa: E402
from DEBmodel import DEBmodel                               # noqa: E402
from gapfill import (GAP_MIN_HOURS_VALID, GAP_SNOW_FRAC,    # noqa: E402
                     fill_daily_gaps)
from sweep_ranges import ranges                             # noqa: E402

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
FAST_TEST = False                         # True: 4 valores por grilla, para probar
PERIOD    = ("2023-04-01 00:00", "2025-03-31 23:00")   # años hidrológicos 2023/24 y 2024/25 (D26.2)
Z0_GRID   = np.geomspace(0.001, 1.0, 4 if FAST_TEST else 30)   # m, ~3 décadas
K_GRID    = np.linspace(0.3, 3.0, 4 if FAST_TEST else 25)      # W m-1 K-1

SITES_ALL    = ["4400_DC", "4500_DC", "4500_T", "4600_T", "4500_I", "4600_I"]
SITES_DEBRIS = [s for s in SITES_ALL if SITES[s]["d"] > 0.0]
SITE_COLORS  = {"4400_DC": '#bf812d', "4500_DC": '#6e4007',
                "4500_T": "silver",   "4600_T": "grey",
                "4500_I": '#35978f',  "4600_I": '#005046'}


# %% 1. VALORES DE REFERENCIA: OPTIMIZADOS, MEDIDOS Y RANGOS
z0_stats = pd.read_csv(Z0_STATS_CSV)
z0_stats["site"] = z0_stats["site"].str.replace("-", "_")
z0_stats = z0_stats.set_index("site")
Z0_MEAS  = z0_stats["z0_median"].to_dict()
Z0_P5P95 = {s: (r["z0_p05"], r["z0_p95"]) for s, r in z0_stats.iterrows()}

k_stats = pd.read_csv(K_STATS_CSV)
k_stats["site"] = k_stats["site"].str.upper().str.replace("-", "_")
K_MEAS = k_stats.set_index("site")["mediana"].to_dict()     # solo 4400-DC y 4500-DC

Z0_RANGE = ranges("z_0_d")   # P10-P90 medido (hielo: P10-0.2 m)
K_RANGE  = ranges("k_d")     # P10-P90 medido (sitios T: el de 4400-DC)

print("Valores de referencia:")
print(pd.DataFrame({
    "z0_opt": {s: SITES[s]["z_0_d"] for s in SITES_ALL},
    "z0_meas": Z0_MEAS,
    "k_opt": {s: SITES[s]["k_d"] for s in SITES_DEBRIS},
    "k_meas": K_MEAS,
}).reindex(SITES_ALL).round(4).to_string())


# %% 2. FUNCIONES: FORZANTES, SIMULACIÓN Y ABLACIÓN TOTAL
def load_forcing(cfg):
    """
    Forzantes de un sitio en PERIOD, como arreglos para la simulación, con el
    calendario diario y las marcas de día incompleto y de día con nieve que usa
    el relleno de vacíos (igual que sweep_parameters.py).
    """
    data = pd.read_csv(os.path.join(INPUT_DIR, cfg["meteo_file"]),
                       na_values=['NaN', 'NA', 'null', '', ' ', 'nan', 'N/A'])
    data['date'] = pd.to_datetime(data['date'])
    data = data[(data['date'] >= PERIOD[0]) & (data['date'] <= PERIOD[1])].copy()
    cal = pd.date_range(pd.Timestamp(PERIOD[0]).normalize(),
                        pd.Timestamp(PERIOD[1]).normalize(), freq='D')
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


def total_ablation(F, cum_arr):
    """
    Ablación total del período (m w.e.) con los días incompletos rellenados
    (gapfill.py, D13.1): toman la media de los días completos sin nieve en +-15 d.
    """
    daily = (pd.Series(np.diff(cum_arr, prepend=0.0), index=pd.DatetimeIndex(F["dates"]))
             .resample('D').sum().reindex(F["cal"], fill_value=0.0))
    fill = fill_daily_gaps(daily, F["gap_day"], ~F["snowy_day"]).to_numpy()
    return float((daily.values + fill).sum())


FORCING = {}


def forcing_of(site):
    """Forzantes de un sitio, cargados una sola vez."""
    if site not in FORCING:
        FORCING[site] = load_forcing(SITES[site])
    return FORCING[site]


# %% 3. BARRIDO DE z0 (todos los sitios; k y albedo de config.py)
t0 = time.time()
abl_z0 = {}
for site in SITES_ALL:
    cfg, F = SITES[site], forcing_of(site)
    abl_z0[site] = [total_ablation(F, simulate_ice(F, cfg, z0) if cfg["d"] == 0.0
                                   else simulate_debris(F, cfg, cfg["k_d"], z0))
                    for z0 in Z0_GRID]
    print(f"  z0 | {site}: listo ({(time.time() - t0) / 60:.1f} min)", flush=True)
pd.DataFrame(abl_z0, index=pd.Index(Z0_GRID, name="z0")).to_csv(Z0_CSV)
print(f"Guardado: {Z0_CSV}")


# %% 4. BARRIDO DE k (sitios con detrito; z0 de config.py)
t0 = time.time()
abl_k = {}
for site in SITES_DEBRIS:
    cfg, F = SITES[site], forcing_of(site)
    abl_k[site] = [total_ablation(F, simulate_debris(F, cfg, k, cfg["z_0_d"]))
                   for k in K_GRID]
    print(f"  k | {site}: listo ({(time.time() - t0) / 60:.1f} min)", flush=True)
pd.DataFrame(abl_k, index=pd.Index(K_GRID, name="k")).to_csv(K_CSV)
print(f"Guardado: {K_CSV}")


# %% 5. RESUMEN: Δabl MEDIDO VS OPTIMIZADO, RANGO Y ELASTICIDAD
# Para cada sitio y parámetro, con la curva interpolada en la grilla:
#   abl_opt / abl_meas  ablación total con el valor optimizado / medido
#   d_abl_pct           100 (abl_meas - abl_opt) / abl_opt
#   swing_pct           rango de la ablación en toda la grilla, en % de abl_opt
#   elasticidad         d ln(abl) / d ln(parámetro) en el valor optimizado
sens_z0 = pd.read_csv(Z0_CSV, index_col="z0")
sens_k = pd.read_csv(K_CSV, index_col="k")


def summarize(curve, x_opt, x_meas):
    x, y = curve.index.to_numpy(float), curve.to_numpy(float)
    a_opt = float(np.interp(x_opt, x, y))
    a_meas = float(np.interp(x_meas, x, y)) if pd.notna(x_meas) else np.nan
    lx, ly = np.log(x), np.log(np.maximum(y, 1e-9))
    return {"opt": x_opt, "meas": x_meas, "abl_opt": a_opt, "abl_meas": a_meas,
            "d_abl_pct": 100 * (a_meas - a_opt) / a_opt,
            "swing_pct": 100 * (y.max() - y.min()) / a_opt,
            "elasticidad": float(np.interp(np.log(x_opt), lx, np.gradient(ly, lx)))}


rows = [{"site": s, "parameter": "z0",
         **summarize(sens_z0[s], SITES[s]["z_0_d"], Z0_MEAS[s])} for s in SITES_ALL]
rows += [{"site": s, "parameter": "k",
          **summarize(sens_k[s], SITES[s]["k_d"], K_MEAS.get(s, np.nan))}
         for s in SITES_DEBRIS]
summary = pd.DataFrame(rows)
summary.to_csv(SUM_CSV, index=False)
print("Sensibilidad de la ablación total (un parámetro por vez):")
print(summary.round(3).to_string(index=False))
print(f"Guardado: {SUM_CSV}")


# %% 6. FIGURAS DE CONTROL (z0 y k)
# Banda clara: P5-P95 del z0 medido. Banda oscura: rango medido P10-P90 (D16.1).
# Línea discontinua y cuadrado: valor optimizado. Punteada y círculo: medido.
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42})


def control_figure(sens, sites, ncols, x_opt, x_meas, bands, xlabel, xlog, name):
    nrows = int(np.ceil(len(sites) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.8 * nrows))
    x = sens.index.to_numpy(float)
    for ax, site in zip(np.ravel(axes), sites):
        col = SITE_COLORS[site]
        for (lo, hi), alpha in bands(site):
            ax.axvspan(lo, hi, color=col, alpha=alpha, lw=0, zorder=0)
        ax.plot(x, sens[site], '-', color=col, lw=2.0, zorder=3)
        xo = x_opt(site)
        ax.axvline(xo, color='0.35', ls='--', lw=1.0, zorder=2)
        ax.plot(xo, np.interp(xo, x, sens[site]), 's', color='0.35', ms=5, zorder=5)
        xm = x_meas(site)
        if pd.notna(xm):
            ax.axvline(xm, color=col, ls=':', lw=1.4, zorder=2)
            ax.plot(xm, np.interp(xm, x, sens[site]), 'o', color=col, mec='black',
                    mew=0.5, ms=6, zorder=6)
        else:
            ax.text(0.95, 0.06, "not measured", transform=ax.transAxes, ha='right',
                    fontsize=7, color='0.5', style='italic')
        if xlog:
            ax.set_xscale('log')
        ax.text(0.05, 0.92, site.replace('_', '-'), transform=ax.transAxes, va='top',
                fontsize=10, fontweight='bold', color=col)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    for ax in np.atleast_2d(axes)[-1, :]:
        ax.set_xlabel(xlabel)
    for ax in np.atleast_2d(axes)[:, 0]:
        ax.set_ylabel("Total ablation (m w.e.)")
    fig.legend(handles=[
        Line2D([], [], color='0.3', lw=2.0, label="Total ablation"),
        Line2D([], [], color='0.35', ls='--', lw=1.0, marker='s', ms=4, label="Optimized"),
        Line2D([], [], color='0.3', ls=':', lw=1.4, marker='o', ms=4, label="Measured")],
        ncol=3, frameon=False, loc='lower center', bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.show()
    print(f"Figura: {path}")


control_figure(sens_z0, SITES_ALL, 3,
               x_opt=lambda s: SITES[s]["z_0_d"], x_meas=lambda s: Z0_MEAS[s],
               bands=lambda s: [(Z0_P5P95[s], 0.06), (Z0_RANGE[s], 0.16)],
               xlabel=r"$z_0$ (m)", xlog=True, name="fig_sensibilidad_z0.png")
control_figure(sens_k, SITES_DEBRIS, 2,
               x_opt=lambda s: SITES[s]["k_d"], x_meas=lambda s: K_MEAS.get(s, np.nan),
               bands=lambda s: [(K_RANGE[s], 0.16)],
               xlabel=r"$k$ (W m$^{-1}$ K$^{-1}$)", xlog=False, name="fig_sensibilidad_k.png")
