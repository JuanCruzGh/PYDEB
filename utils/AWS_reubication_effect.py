# -*- coding: utf-8 -*-
"""
AWS_reubication_effect.py

Efecto de la reubicación de la AWS Mulas (feb-2025, C1 -> C2) en el viento del
forzante y, a través de él, en la ablación y su reparto entre fusión y
sublimación (punto 24, D24.2). Incluye la comparación del viento de las dos
estaciones con ERA5-Land.

Viento del forzante (D7.2): las dos estaciones se llevan a un nivel intermedio
común, el promedio de sus medianas (C1 x 0.768, C2 x 1.434; mediana 4.25 m s-1).
Como la homogeneización es un factor por estación, cada escenario se obtiene
multiplicando el viento de forcings_v2 por un factor por período:

  Escenario            período C1 (hasta 2025-02-09)   período C2 (desde 2025-02-22)
  actual               1                               1
  A: todo como C1      m1 / t                          m1 / t
  B: todo como C2      m2 / t                          m2 / t
  sin homogeneizar     m1 / t (C1 crudo)               m2 / t (C2 crudo)

  m1, m2 = medianas de C1 y C2; t = (m1 + m2) / 2 (aws_interpolation_parameters.csv).
El escenario A conserva el ciclo diario de C2 en su período (solo cambia el
nivel), y B el de C1; los factores igualan medianas, no regímenes.

Todas las corridas usan los parámetros de config.py (D20.1), calibrados con el
viento homogeneizado: los escenarios miden la sensibilidad al viento, no
calibraciones alternativas. Simulación y relleno (D13.1) idénticos a
sweep_parameters.py y DEBruncode.py.

Cifras por sitio y escenario
  - ventana común 2024-02-18 a 2026-02-18 (D25.2): ablación, fusión,
    sublimación neta (D11.1) y su fracción, y cambio respecto de 'actual';
  - por año de baliza: 2024-25 (viento de C1) y 2025-26 (viento de C2), para
    ver el salto de la reubicación en la sublimación;
  - RMSE contra todas las lecturas de baliza.
Control: el escenario 'actual' reproduce la ablación de DEBruncode.py.

ERA5-Land: un punto de grilla (-32.66, -70.09), viento a 10 m de u10 y v10,
pasado de UTC a hora local (UTC-3, como las estaciones). Se compara con las
estaciones crudas en su período: medianas, cociente y correlación horaria y
diaria. D7.1 ya lo usaba solo como evidencia cualitativa.

Celdas
    0. Configuración: rutas, módulos del modelo, constantes y escenarios.
    1. Viento: estaciones crudas, forzante y ERA5-Land; comparación.  -> CSV
    2. Funciones: forzantes, simulación y evaluación.
    3. Escenarios de viento en los seis sitios (~6 min).                -> CSV
    4. Tabla resumen (lee el CSV de 3).                                  -> CSV
    5. Figura: viento de las estaciones, del forzante y de ERA5-Land.

Insumos (datasets/): aws_series/2.08 MUL hot.xlsx (C1) y 2.08 MUL.xlsx (C2),
hoja 'hour'; era5_land/ERA5_Land_hourly_<aaaa>_<mm>_HorconesSuperior.nc
(2023-2025) y su extracción era5_land/era5_land_viento_horcones.csv (la celda 1
la crea si no existe; leer los .nc requiere netCDF4). El paquete incluye
solo el CSV, así que los .nc no hacen falta.

Salidas (outputs/AWS_reubication_effect/):
    viento_estaciones_era5_estadisticos.csv   comparación por período
    viento_mensual.csv, viento_ciclo_diario.csv
    escenarios_viento_diario.csv              fusión y sublimación diarias rellenadas
    escenarios_viento_resumen.csv             tabla por sitio y escenario
    figS05_wind_relocation_era5.png/.pdf  (Fig. S5 del suplemento)
"""

# %% 0. CONFIGURACIÓN
import glob
import os
import sys
import time

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del paquete
PYDEB_DIR = os.path.join(ROOT, "scripts", "PYDEB_rev1")
DATASETS  = os.path.join(ROOT, "datasets")
INPUT_DIR = os.path.join(DATASETS, "forcings_v2")
PARAMS_CSV  = os.path.join(DATASETS, "aws_interpolation_parameters.csv")
STAKES_XLSX = os.path.join(DATASETS, "ablation_stakes_v1.xlsx")
AWS_FILES = {"C1": os.path.join(DATASETS, "aws_series", "2.08 MUL hot.xlsx"),
             "C2": os.path.join(DATASETS, "aws_series", "2.08 MUL.xlsx")}
AWS_WIND_COL = {"C1": "ws_ms", "C2": "ws_mea_ms"}         # viento medio horario
ERA5_DIR  = os.path.join(DATASETS, "era5_land")
ERA5_CSV  = os.path.join(ERA5_DIR, "era5_land_viento_horcones.csv")
RUNS_DIR  = os.path.join(ROOT, "outputs", "pydeb_runs")     # DEBruncode.py
OUT_DIR   = os.path.join(ROOT, "outputs", "AWS_reubication_effect")
os.makedirs(OUT_DIR, exist_ok=True)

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
from gapfill import GAP_MIN_HOURS_VALID, fill_daily_gaps    # noqa: E402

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

# Períodos de la estación (forcings_PYDEB.py)
C1_END   = pd.Timestamp("2025-02-09 09:00")    # último dato de Mulas C1
C2_START = pd.Timestamp("2025-02-22 16:00")    # primer dato de Mulas C2
DATE_START, DATE_END = pd.Timestamp("2023-02-22"), pd.Timestamp("2026-02-28")   # DEBruncode.py
COMMON_WINDOW = (pd.Timestamp("2024-02-18"), pd.Timestamp("2026-02-18"))        # D25.2
STAKE_YEARS = {"2024-25 (C1)": (pd.Timestamp("2024-02-18"), pd.Timestamp("2025-02-18")),
               "2025-26 (C2)": (pd.Timestamp("2025-02-18"), pd.Timestamp("2026-02-18"))}
UTC_OFFSET_H = -3                              # ERA5-Land (UTC) -> hora local
SITES_ALL = ["4400_DC", "4500_DC", "4500_T", "4600_T", "4500_I", "4600_I"]

# Escenarios: factor sobre el viento de forcings_v2 en (período C1, período C2)
_p = pd.read_csv(PARAMS_CSV).set_index("parameter")["value"]
M1, M2 = float(_p["u_median_C1"]), float(_p["u_median_C2"])
TARGET = 0.5 * (M1 + M2)
SCENARIOS = {"actual": (1.0, 1.0),
             "A_como_C1": (M1 / TARGET, M1 / TARGET),
             "B_como_C2": (M2 / TARGET, M2 / TARGET),
             "sin_homogeneizar": (M1 / TARGET, M2 / TARGET)}
print(f"Medianas: C1 {M1:.3f}, C2 {M2:.3f}, nivel intermedio {TARGET:.3f} m s-1")
print("Factores (C1, C2):", {k: tuple(round(f, 3) for f in v) for k, v in SCENARIOS.items()})

COLORS = {"C1": "0.15", "C2": "#35978f", "ERA5": "#bf812d", "forzante": "0.6"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


# %% 1. VIENTO: ESTACIONES CRUDAS, FORZANTE Y ERA5-LAND
def era5_land_wind():
    """Viento a 10 m de ERA5-Land (m s-1) en hora local; crea el CSV si no existe."""
    if not os.path.exists(ERA5_CSV):
        import xarray as xr                       # requiere netCDF4 o h5netcdf
        parts = []
        for f in sorted(glob.glob(os.path.join(ERA5_DIR, "ERA5_Land_hourly_*_HorconesSuperior.nc"))):
            with xr.open_dataset(f) as ds:
                u = ds["u10"].squeeze().to_series()
                v = ds["v10"].squeeze().to_series()
            parts.append(pd.DataFrame({"u10": u, "v10": v}))
        e = pd.concat(parts).sort_index()
        e.index = e.index + pd.Timedelta(hours=UTC_OFFSET_H)
        e.index.name = "date_local"
        e["ws_ms"] = np.hypot(e["u10"], e["v10"])
        e.to_csv(ERA5_CSV)
        print(f"Creado: {ERA5_CSV}")
    return pd.read_csv(ERA5_CSV, parse_dates=["date_local"]).set_index("date_local")["ws_ms"]


def station_wind(key):
    """Viento medio horario crudo de una estación (hoja 'hour'; 0-50 m s-1, como D7.3)."""
    df = pd.read_excel(AWS_FILES[key], sheet_name="hour")
    df["date_h"] = pd.to_datetime(df["date_h"], errors="coerce")
    df = df.dropna(subset=["date_h"]).set_index("date_h").sort_index()
    s = df.loc[~df.index.duplicated(keep="first"), AWS_WIND_COL[key]].astype(float)
    s = s.where((s >= 0) & (s <= 50))
    return s.loc[:C1_END] if key == "C1" else s.loc[C2_START:]


FIG_START = pd.Timestamp("2023-01-01")         # comparación y figura: 2023-2025
ERA5 = era5_land_wind().loc[FIG_START:]
forcing = pd.read_csv(os.path.join(INPUT_DIR, "met_data_4500_I.csv"), parse_dates=["date"],
                      usecols=["date", "u_ms"]).set_index("date")["u_ms"]
WIND = {"C1": station_wind("C1").loc[FIG_START:], "C2": station_wind("C2"),
        "ERA5": ERA5, "forzante": forcing.loc[FIG_START:]}

stat_rows = []
for key, period in (("C1", (DATE_START, C1_END)), ("C2", (C2_START, ERA5.index.max()))):
    st = WIND[key].loc[period[0]:period[1]].dropna()
    er = ERA5.reindex(st.index)
    ok = er.notna()
    d_st, d_er = st[ok].resample("D").mean(), er[ok].resample("D").mean()
    stat_rows.append({"estacion": key, "desde": period[0].date(), "hasta": st.index.max().date(),
                      "horas": int(ok.sum()), "mediana_estacion": st.median(),
                      "mediana_era5": er[ok].median(), "cociente_medianas": st.median() / er[ok].median(),
                      "r_horario": st[ok].corr(er[ok]), "r_diario": d_st.corr(d_er)})
STATS = pd.DataFrame(stat_rows)
STATS.to_csv(os.path.join(OUT_DIR, "viento_estaciones_era5_estadisticos.csv"), index=False)
print("Viento de las estaciones (crudo) frente a ERA5-Land:")
print(STATS.round(3).to_string(index=False))
print("Mediana anual de ERA5-Land (m s-1):",
      ERA5.groupby(ERA5.index.year).median().round(2).to_dict())

monthly = pd.concat([pd.DataFrame({k: s.resample("MS").median() for k, s in WIND.items()}),
                     pd.DataFrame({f"{k}_std": s.resample("MS").std() for k, s in WIND.items()})],
                    axis=1)                      # mediana mensual y desvío estándar de las horas del mes
monthly.to_csv(os.path.join(OUT_DIR, "viento_mensual.csv"))
cycle = pd.DataFrame({k: s.groupby(s.index.hour).mean() for k, s in WIND.items()})
cycle.index.name = "hora_local"
cycle.to_csv(os.path.join(OUT_DIR, "viento_ciclo_diario.csv"))


# %% 2. FUNCIONES: FORZANTES, SIMULACIÓN Y EVALUACIÓN
CAL = pd.date_range(DATE_START, DATE_END, freq="D")


def load_forcing(cfg):
    """Forzantes del sitio en DATE_START-DATE_END (igual que sweep_parameters.py)."""
    data = pd.read_csv(os.path.join(INPUT_DIR, cfg["meteo_file"]),
                       na_values=['NaN', 'NA', 'null', '', ' ', 'nan', 'N/A'])
    data['date'] = pd.to_datetime(data['date'])
    data = data[(data['date'] >= DATE_START) & (data['date'] <= DATE_END)].copy()
    snowy = (data.set_index('date')['snow_presence'].fillna(0).resample('D').mean()
             .reindex(CAL).fillna(0) >= 0.5).to_numpy()
    data = data.dropna(subset=CRITICAL_VARS).reset_index(drop=True)
    data['r_mm'] = data['r_mm'].fillna(0.0)
    data['rh_sfc_per'] = data['rh_sfc_per'].clip(upper=100.0).fillna(100.0)
    dates = pd.DatetimeIndex(data['date'])
    T_a_C = data['t_a_k'].to_numpy(float) - 273.15
    p_a = data['p_a_pa'].to_numpy(float)
    e_s = 610.8 * np.exp(17.27 * T_a_C / (237.3 + T_a_C))
    e_a = data['rh_a_per'].to_numpy(float) * e_s / 100.0
    dt_h = np.diff(dates.values).astype('timedelta64[s]').astype(float) / 3600.0
    n_hours = pd.Series(1.0, index=dates).resample('D').count().reindex(CAL, fill_value=0)
    return {"dates": dates, "T_a_C": T_a_C,
            "Sdown": data['sdown_wm2'].to_numpy(float),
            "Ldown": data['ldown_wm2'].to_numpy(float),
            "u": data['u_ms'].to_numpy(float),
            "q_a": 0.622 * e_a / (p_a - 0.378 * e_a),
            "RH_sfc": data['rh_sfc_per'].to_numpy(float),
            "r_ms": data['r_mm'].to_numpy(float) / (1000.0 * timestep),
            "p_a": p_a, "snow": data['snow_presence'].fillna(0).astype(int).to_numpy(),
            "reset": np.concatenate([[False], dt_h > 3.0]), "nt": len(data),
            "gap_day": (n_hours < GAP_MIN_HOURS_VALID).to_numpy(), "snowy_day": snowy}


def simulate(F, cfg, u):
    """Fusión y sublimación neta horarias del glaciar (m w.e.) con el viento u."""
    melt, subl = np.zeros(F["nt"]), np.zeros(F["nt"])
    ice = cfg["d"] == 0.0
    T_s_in = float(F["T_a_C"][0])
    T_d_in = np.linspace(T_s_in, T_f, N, dtype=np.float64)[:-1]
    for t in range(F["nt"]):
        Ta = float(F["T_a_C"][t])
        if not ice and (F["reset"][t] or F["snow"][t] == 1):
            T_s_in = Ta
            T_d_in = np.linspace(Ta, T_f, N, dtype=np.float64)[:-1]
        if F["snow"][t] == 1:
            continue
        if ice:
            res = CleanIceModel(
                timestep, float(F["Sdown"][t]), float(F["Ldown"][t]), Ta, float(u[t]),
                float(F["q_a"][t]), float(F["r_ms"][t]), cfg["albedo_i"], cfg["epsilon_i"],
                cfg["z_0_d"], g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, float(F["p_a"][t]), z_a)
            melt[t] = float(res[0])
            L_eff = L_s if float(res[1]) < T_f else L_v
            subl[t] = -float(res[6]) * timestep / L_eff / 1000.0
        else:
            res = DEBmodel(
                timestep, float(F["Sdown"][t]), float(F["Ldown"][t]), Ta, float(u[t]),
                float(F["q_a"][t]), float(F["RH_sfc"][t]), float(F["r_ms"][t]),
                T_s_in, T_d_in, cfg["d"], z_a, cfg["z_0_d"], cfg["k_d"], cfg["rho_d"],
                cfg["c_d"], cfg["epsilon_d"], cfg["albedo_d"], range_, N,
                g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, float(F["p_a"][t]))
            melt[t] = float(res[0])
            T_s_in = float(res[1])
            T_d_in = np.array(res[2], dtype=np.float64)
    return melt, subl


def daily_filled(F, hourly):
    """Serie diaria rellenada (D13.1) en los días incompletos sin nieve."""
    daily = pd.Series(hourly, index=F["dates"]).resample("D").sum().reindex(CAL, fill_value=0.0)
    return daily + fill_daily_gaps(daily, F["gap_day"], ~F["snowy_day"]).to_numpy()


STAKES = pd.read_excel(STAKES_XLSX, parse_dates=["start_date", "end_date"])


def stake_rmse(site, ablation_daily):
    """RMSE contra todas las lecturas: acumulada desde la instalación hasta la lectura."""
    s = STAKES[STAKES["site"] == site]
    cum = ablation_daily[ablation_daily.index >= s["start_date"].min()].cumsum()
    resid = [cum.loc[:e].iloc[-1] - o for e, o in zip(s["end_date"], s["cum_ablation_mweq"])]
    return float(np.sqrt(np.mean(np.square(resid))))


# %% 3. ESCENARIOS DE VIENTO EN LOS SEIS SITIOS
t0 = time.time()
rows = []
for site in SITES_ALL:
    cfg = SITES[site]
    F = load_forcing(cfg)
    in_c1 = F["dates"] <= C1_END
    for name, (f1, f2) in SCENARIOS.items():
        u = F["u"] * np.where(in_c1, f1, f2)
        melt, subl = simulate(F, cfg, u)
        rows.append(pd.DataFrame({"site": site, "escenario": name, "date": CAL,
                                  "fusion": daily_filled(F, melt).to_numpy(),
                                  "sublimacion_neta": daily_filled(F, subl).to_numpy()}))
    print(f"  {site}: {len(SCENARIOS)} escenarios | {(time.time() - t0) / 60:.1f} min", flush=True)
DAILY = pd.concat(rows, ignore_index=True)
DAILY.to_csv(os.path.join(OUT_DIR, "escenarios_viento_diario.csv"), index=False)

# Control: 'actual' reproduce DEBruncode
for site in SITES_ALL:
    d = DAILY[(DAILY["site"] == site) & (DAILY["escenario"] == "actual")]
    deb = (pd.read_csv(os.path.join(RUNS_DIR, f"ablation_filled_{site}.csv"), parse_dates=["Fecha"])
           .set_index("Fecha")["ablation_m_we"].resample("D").sum().reindex(CAL, fill_value=0.0))
    print(f"  control {site}: actual {(d['fusion'] + d['sublimacion_neta']).sum():.3f} | "
          f"DEBruncode {deb.sum():.3f} m w.e.")


# %% 4. TABLA RESUMEN
DAILY = pd.read_csv(os.path.join(OUT_DIR, "escenarios_viento_diario.csv"), parse_dates=["date"])
DAILY["ablacion"] = DAILY["fusion"] + DAILY["sublimacion_neta"]
summary = []
for (site, name), d in DAILY.groupby(["site", "escenario"], sort=False):
    d = d.set_index("date")
    w = d.loc[COMMON_WINDOW[0]:COMMON_WINDOW[1] - pd.Timedelta(days=1)]
    row = {"site": site, "escenario": name,
           "ablacion": w["ablacion"].sum(), "fusion": w["fusion"].sum(),
           "sublimacion_neta": w["sublimacion_neta"].sum(),
           "sublimacion_pct": 100 * w["sublimacion_neta"].sum() / w["ablacion"].sum(),
           "rmse_balizas": stake_rmse(site, d["ablacion"])}
    for label, (a, b) in STAKE_YEARS.items():
        y = d.loc[a:b - pd.Timedelta(days=1)]
        row[f"sublimacion_{label[:7]}"] = y["sublimacion_neta"].sum()
        row[f"ablacion_{label[:7]}"] = y["ablacion"].sum()
    summary.append(row)
SUMMARY = pd.DataFrame(summary)
ref = SUMMARY[SUMMARY["escenario"] == "actual"].set_index("site")
for col in ("ablacion", "fusion", "sublimacion_neta"):
    SUMMARY[f"{col}_cambio_pct"] = [100 * (r[col] / ref.loc[r["site"], col] - 1)
                                    if ref.loc[r["site"], col] else np.nan
                                    for _, r in SUMMARY.iterrows()]
SUMMARY.to_csv(os.path.join(OUT_DIR, "escenarios_viento_resumen.csv"), index=False)
pd.set_option("display.width", 220)
print("Escenarios de viento, ventana 2024-02-18 a 2026-02-18 (m w.e.):")
print(SUMMARY[["site", "escenario", "ablacion", "fusion", "sublimacion_neta", "sublimacion_pct",
               "ablacion_cambio_pct", "fusion_cambio_pct", "sublimacion_neta_cambio_pct",
               "rmse_balizas"]].round(3).to_string(index=False))
print("\nSublimación neta por año de baliza (m w.e.), sitios de hielo:")
print(SUMMARY[SUMMARY["site"].str.endswith("_I")][
    ["site", "escenario", "sublimacion_2024-25", "sublimacion_2025-26"]].round(3).to_string(index=False))


# %% 5. FIGURA: VIENTO DE LAS ESTACIONES, DEL FORZANTE Y DE ERA5-LAND
# a: mediana mensual 2023-2025; con SHOW_STD = True, +-1 desvío estándar de las
#    horas del mes: banda sutil en C1, C2 y ERA5-Land y líneas punteadas sin
#    relleno en el forzante (se superpone con las estaciones).
# b: ciclo diario medio (hora local) de cada serie en todo su período.
# Línea vertical: reubicación.
from matplotlib.patches import Patch

SHOW_STD  = False       # True: dibuja +-1 desvío en el panel a; False: solo medianas
STD_ALPHA = 0.10
CM = 1 / 2.54
monthly = pd.read_csv(os.path.join(OUT_DIR, "viento_mensual.csv"), index_col=0, parse_dates=True)
cycle = pd.read_csv(os.path.join(OUT_DIR, "viento_ciclo_diario.csv"), index_col=0)
monthly = monthly.loc[:"2025-12-31"]

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(18 * CM, 5.6 * CM),
                                 gridspec_kw={"width_ratios": [2.3, 1]})
ax_a.axvline(pd.Timestamp("2025-02-15"), color="0.75", lw=0.6, ls=":", zorder=0)

if SHOW_STD:
    for key in ("C1", "C2", "ERA5"):                     # banda sutil
        med, sd = monthly[key], monthly[f"{key}_std"]
        ax_a.fill_between(monthly.index, (med - sd).clip(lower=0), med + sd,
                          color=COLORS[key], alpha=STD_ALPHA, lw=0, zorder=1)
    med, sd = monthly["forzante"], monthly["forzante_std"]  # líneas punteadas
    for bound in ((med - sd).clip(lower=0), med + sd):
        ax_a.plot(monthly.index, bound, ":", color=COLORS["forzante"], lw=0.7, zorder=2)

ax_a.plot(monthly.index, monthly["C1"], "-", color=COLORS["C1"], lw=1.2, zorder=3)
ax_a.plot(monthly.index, monthly["C2"], "-", color=COLORS["C2"], lw=1.2, zorder=3)
ax_a.plot(monthly.index, monthly["forzante"], "-", color=COLORS["forzante"], lw=0.9, zorder=3)
ax_a.plot(monthly.index, monthly["ERA5"], "--", color=COLORS["ERA5"], lw=1.0, zorder=3)
ax_a.text(pd.Timestamp("2025-02-25"), 0.97, "relocation", transform=ax_a.get_xaxis_transform(),
          fontsize=6, color="0.5", va="top")
ax_a.set_ylabel(r"Monthly median wind speed (m s$^{-1}$)")
ax_a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax_a.set_ylim(bottom=0)

h = cycle.index.to_numpy()
ax_b.plot(h, cycle["C1"], "-", color=COLORS["C1"], lw=1.2)
ax_b.plot(h, cycle["C2"], "-", color=COLORS["C2"], lw=1.2)
ax_b.plot(h, cycle["forzante"], "-", color=COLORS["forzante"], lw=0.9)
ax_b.plot(h, cycle["ERA5"], "--", color=COLORS["ERA5"], lw=1.0)
ax_b.set_xlim(0, 23)
ax_b.set_xticks([0, 6, 12, 18])
ax_b.set_xlabel("Hour of day (local time)")
ax_b.set_ylabel(r"Mean wind speed (m s$^{-1}$)")
ax_b.set_ylim(bottom=0)

for ax, letter in ((ax_a, "a"), (ax_b, "b")):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5)
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=8, fontweight="bold",
            ha="right", va="bottom")

handles = [
    Line2D([], [], color=COLORS["C1"], lw=1.2, label="AWS Mulas C1"),
    Line2D([], [], color=COLORS["C2"], lw=1.2, label="AWS Mulas C2"),
    Line2D([], [], color=COLORS["ERA5"], lw=1.0, ls="--", label="ERA5-Land (10 m)"),
    Line2D([], [], color=COLORS["forzante"], lw=0.9, label="Model forcing (homogenized)")]
if SHOW_STD:
    handles += [
        Line2D([], [], color=COLORS["forzante"], lw=0.7, ls=":", label=r"Model forcing $\pm$1 SD (a)"),
        Patch(facecolor="0.5", alpha=0.25, lw=0, label=r"$\pm$1 SD (a)")]
ncol, legend_y, bottom = (3, -0.10, 0.14) if SHOW_STD else (4, -0.04, 0.08)
fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False,
           bbox_to_anchor=(0.5, legend_y), handlelength=1.8, columnspacing=1.6,
           labelspacing=0.4)
fig.tight_layout(rect=[0, bottom, 1, 1], w_pad=2.0)
path = os.path.join(OUT_DIR, "figS05_wind_relocation_era5.png")   # Fig. S5 del suplemento
fig.savefig(path, dpi=300, bbox_inches="tight")
fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight")
plt.show()
print(f"Figura: {path}")