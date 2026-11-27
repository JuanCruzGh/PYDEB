# -*- coding: utf-8 -*-
"""
sweep_parameters.py

Barrido de parámetros de PYDEB contra las balizas de ablación.

Celdas
    0. Configuración: rutas, módulos del modelo, constantes y opciones.
    1. Funciones comunes: balizas, forzantes, simulación, relleno y evaluación.
    2. Barrido de detrito: k x z0 en 4400-DC y 4500-DC; z0 con k fijo en
       4500-T y 4600-T (k adoptado en 4400-DC, D19.6).
    3. Barrido de hielo: z0 (albedo fijo por sitio, D19.5) en 4500-I y 4600-I.
    4. Tabla S4: envolvente de equifinalidad a partir de las salidas de 2 y 3.

Las celdas 2 y 3 son independientes entre sí (ambas necesitan 0 y 1); la 4 lee
los CSV que escriben la 2 y la 3. Cada celda imprime el tiempo por corrida.
En la celda 2, 4400-DC tiene que correr antes que 4500-T y 4600-T, porque de
ahí sale su k (el orden de DEBRIS_SITES ya lo garantiza).

Rangos y grillas: tabla única scripts/sweep_parameters_range.csv (P10-P90
medidos; z0 del hielo hasta 0.2 m), leída con scripts/sweep_ranges.py.

Evaluación de cada combinación de parámetros (contra cada lectura de baliza):
  - La ablación simulada se rellena en los días con vacíos de forzante con
    PYDEB_rev1/gapfill.py (D13.1). La serie rellenada es la estimación central
    ("sim_mid"); la serie sin relleno ("sim_min") y la rellenada ("sim_max")
    forman la banda de vacíos.
  - Residuo = estimación central - observado. RMSE por sitio sobre todas las
    lecturas.
  - Combinación aceptable (D19.2) = la estimación central cae dentro de
    obs +- err en TODAS las lecturas del sitio. El solape de la banda de vacíos
    con obs +- err se guarda solo como información (columna 'solapa').
  - Valor adoptado (D19.3) = la combinación aceptable de menor RMSE. Si un
    sitio no tiene ninguna (D19.4), se adopta la de menor RMSE (en hielo, con
    sublimación <= SUBL_MAX) y se marca opt_aceptable = False.
  - Todas las lecturas se evalúan como obs +- err, también las de balizas
    perdidas: el valor medido ya considera la pérdida y el error cubre lo que
    se estima posible (D19.1). La columna 'lost' es solo informativa.
  - Hielo: además, sublimación <= SUBL_MAX (50 %) de la ablación total
    (D17.1; Ayala et al., 2017, J. Glaciol.).
  - Detrito delgado (4500-T, 4600-T): con 6-9 cm de detrito las balizas no
    restringen k (la RMSE casi no cambia con k), así que se usa el k adoptado
    en 4400-DC, sostenido por la medición de los HOBO, y se calibra solo z0
    (D19.6).

Salidas (outputs/sweep_parameters/):
  barrido_detrito_k_z0_mapa_rmse_<sitio>.png      mapa de RMSE y región aceptable
                                                   (sitios T: RMSE vs z0 con k fijo)
  barrido_detrito_k_z0_todas_las_combinaciones.csv una fila por combinación y lectura
  barrido_detrito_k_z0_resumen_por_sitio.csv       óptimo y rangos aceptables
  barrido_hielo_z0_figura.png / .pdf               RMSE y sublimación vs z0
  barrido_hielo_z0_todos_los_valores.csv           una fila por z0 y lectura
  barrido_hielo_z0_resumen_por_sitio.csv           valor adoptado y rango aceptable
  barrido_tabla_S4_equifinalidad.csv               Tabla S4 del suplemento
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
PYDEB_DIR   = os.path.join(ROOT, "scripts", "PYDEB_rev1")
INPUT_DIR   = os.path.join(ROOT, "datasets", "forcings_v2")
STAKES_XLSX = os.path.join(ROOT, "datasets", "ablation_stakes_v1.xlsx")
OUT_DIR     = os.path.join(ROOT, "outputs", "sweep_parameters")
os.makedirs(OUT_DIR, exist_ok=True)

# Usar siempre los módulos de scripts/PYDEB_rev1 aunque la sesión tenga
# cargados otros con el mismo nombre. sweep_ranges.py está en scripts/.
for _d in (os.path.join(ROOT, "scripts"), PYDEB_DIR):
    if _d in sys.path:
        sys.path.remove(_d)
    sys.path.insert(0, _d)
for _m in ("config", "H", "Lat", "Lup", "P", "G", "DEBmodel", "CleanIceModel",
           "debristemp", "gapfill", "sweep_ranges"):
    sys.modules.pop(_m, None)

from CleanIceModel import CleanIceModel                     # noqa: E402
from config import CONSTANTS, MODEL                         # noqa: E402
from DEBmodel import DEBmodel                               # noqa: E402
from gapfill import (GAP_MIN_HOURS_VALID, GAP_SNOW_FRAC,    # noqa: E402
                     fill_daily_gaps)
from sweep_ranges import n_grid, param_range                # noqa: E402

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
FAST_TEST = False          # True: grillas de 4 x 4 (detrito) y 6 (hielo) para probar
# Hielo: sublimación máxima de una combinación plausible (D17.1). Por encima del
# 50 % la ablación estaría dominada por la sublimación, régimen que en los Andes
# semiáridos aparece en sitios más altos, fríos y ventosos (> 75 % solo por encima
# de 5500 m en Juncal Norte, 33° S; Ayala et al., 2017, J. Glaciol.).
SUBL_MAX  = 0.50
# Detrito delgado: k fijo, tomado del valor adoptado (D19.3) en el sitio indicado
# (D19.6). Solo se barre z0.
K_FROM = {"4500_T": "4400_DC", "4600_T": "4400_DC"}
LOST_MANUAL = {("4600_I", "2026-02-19")}   # baliza perdida que h_m no identifica (solo se informa)

# Sitios. d, rho_d, c_d, epsilon y albedo del detrito son fijos (config.py);
# los rangos de k, z0 y el albedo del hielo salen de sweep_parameters_range.csv.
DEBRIS_SITES = {
    "4400_DC": {"meteo_file": "met_data_4400_DC.csv", "d": 0.53},
    "4500_T":  {"meteo_file": "met_data_4500_T.csv",  "d": 0.09},
    "4500_DC": {"meteo_file": "met_data_4500_DC.csv", "d": 0.68},
    "4600_T":  {"meteo_file": "met_data_4600_T.csv",  "d": 0.06},
}
DEBRIS_FIXED = {"rho_d": 2685, "c_d": 816, "epsilon_d": 0.94, "albedo_d": 0.13}
ICE_SITES = {
    "4500_I": {"meteo_file": "met_data_4500_I.csv", "epsilon_i": 0.97},
    "4600_I": {"meteo_file": "met_data_4600_I.csv", "epsilon_i": 0.97},
}
for _s, _c in DEBRIS_SITES.items():
    _c.update(DEBRIS_FIXED, k_rng=param_range(_s, "k_d"), z0_rng=param_range(_s, "z_0_d"))
for _s, _c in ICE_SITES.items():
    _c.update(z0_rng=param_range(_s, "z_0_d"), albedo_i=param_range(_s, "albedo_i")[0])

# Cantidad de valores de cada grilla, por sitio (sweep_parameters_range.csv)
N_K  = {s: 4 if FAST_TEST else n_grid("k_d", s) for s in DEBRIS_SITES}
N_Z0 = {s: (4 if s in DEBRIS_SITES else 6) if FAST_TEST else n_grid("z_0_d", s)
        for s in list(DEBRIS_SITES) + list(ICE_SITES)}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
})


# %% 1. FUNCIONES COMUNES
def load_stakes():
    """Lecturas de baliza; 'lost' = baliza perdida (h_m = 3 m o LOST_MANUAL)."""
    st = pd.read_excel(STAKES_XLSX)
    st['start_date'] = pd.to_datetime(st['start_date'])
    st['end_date'] = pd.to_datetime(st['end_date'])
    st['site_norm'] = st['site'].str.replace(r'_C$', '', regex=True)
    st['lost'] = (np.isclose(st['h_m'].astype(float), 3.0)
                  | st.apply(lambda r: (r['site_norm'], str(r['end_date'].date()))
                             in LOST_MANUAL, axis=1))
    return st


STAKES = load_stakes()


def stakes_of(site):
    """Lecturas de un sitio, ordenadas por fecha (None si no hay)."""
    s = STAKES[STAKES['site_norm'] == site].sort_values('end_date')
    if s.empty:
        return None
    print(f"  Balizas {site}: " + " | ".join(
        f"{r['end_date'].date()} {r['cum_ablation_mweq']:.2f}±"
        f"{r['cum_ablation_err_mweq']:.2f}{' (perdida)' if r['lost'] else ''}"
        for _, r in s.iterrows()))
    return s[['start_date', 'end_date', 'cum_ablation_mweq',
              'cum_ablation_err_mweq', 'lost']].reset_index(drop=True)


def season_of(ts):
    """Temporada de ablación (noviembre a octubre) de una fecha."""
    return f"{ts.year}-{ts.year + 1}" if ts.month >= 11 else f"{ts.year - 1}-{ts.year}"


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
    print(f"  Días incompletos: {int((gap_day & ~snowy_day).sum())} sin nieve "
          f"(se rellena la superficie), {int((gap_day & snowy_day).sum())} con nieve.")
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
    con la L del flujo (D11.1). Devuelve (acumulada, fusión total, sublimación
    neta total).
    """
    cum_arr = np.empty(F["nt"])
    cum_m, cum_s = 0.0, 0.0
    for t in range(F["nt"]):
        if F["snow"][t] != 1:
            res = CleanIceModel(
                timestep, float(F["Sdown"][t]), float(F["Ldown"][t]),
                float(F["T_a_C"][t]), float(F["u"][t]), float(F["q_a"][t]),
                float(F["r_ms"][t]), cfg["albedo_i"], cfg["epsilon_i"], z_0_d,
                g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, float(F["p_a"][t]), z_a)
            cum_m += float(res[0])
            L_eff = L_s if float(res[1]) < T_f else L_v
            cum_s += -float(res[6]) * timestep / L_eff / 1000.0
        cum_arr[t] = cum_m + cum_s
    return cum_arr, cum_m, cum_s


def gap_band(F, cum_arr):
    """
    Ablación diaria acumulada sin relleno (sim_min) y rellenada (sim_max),
    con gapfill.py: los días incompletos sin nieve toman la media de los días
    completos sin nieve en +-15 d.
    """
    daily = (pd.Series(np.diff(cum_arr, prepend=0.0), index=pd.DatetimeIndex(F["dates"]))
             .resample('D').sum().reindex(F["cal"], fill_value=0.0))
    fill = fill_daily_gaps(daily, F["gap_day"], ~F["snowy_day"]).to_numpy()
    return daily.cumsum().values, (daily.values + fill).cumsum()


def evaluate(F, cum_min, cum_max, stakes):
    """
    Compara la ablación simulada con cada lectura (obs +- err, también las de
    balizas perdidas; D19.1). Devuelve (RMSE, combinación aceptable según D19.2,
    detalle por lectura). Estimación central = serie rellenada. 'ok' = la
    estimación central cae en obs +- err; 'solapa' = la banda de vacíos se
    solapa con obs +- err (solo informativo).
    """
    resid_all, ok_all, detail = [], [], []
    for _, b in stakes.iterrows():
        idx = min(np.searchsorted(F["cal_np"], np.datetime64(b['end_date'].normalize()),
                                  side='left'), len(F["cal_np"]) - 1)
        s_min, s_max = cum_min[idx], cum_max[idx]
        s_mid = s_max
        obs, err = b['cum_ablation_mweq'], b['cum_ablation_err_mweq']
        lo, hi = obs - err, obs + err
        ok = bool(lo <= s_mid <= hi)                     # D19.2
        overlap = bool((s_min <= hi) and (s_max >= lo))
        resid = s_mid - obs
        resid_all.append(resid)
        ok_all.append(ok)
        detail.append({"end_date": b['end_date'], "obs": obs, "err": err,
                       "lost": bool(b['lost']), "sim_min": s_min, "sim_max": s_max,
                       "sim_mid": s_mid, "resid": resid, "ok": ok, "solapa": overlap})
    if not resid_all:
        return np.nan, False, detail
    return float(np.sqrt(np.mean(np.square(resid_all)))), bool(np.all(ok_all)), detail


# %% 2. BARRIDO DE DETRITO: k x z0 (sitios T: z0 con k fijo)
rows_deb, summary_deb, ADOPTED_K = [], [], {}
for site, cfg in DEBRIS_SITES.items():
    k_src = K_FROM.get(site)
    print(f"\n{'=' * 70}\n  {site}: detrito, "
          + (f"z0 con k fijo = k adoptado en {k_src}" if k_src else "k x z0"))
    stakes = stakes_of(site)
    if stakes is None:
        continue
    F = load_forcing(cfg, stakes['start_date'].min(),
                     stakes['end_date'].max() + pd.Timedelta(days=1))
    if k_src:
        if k_src not in ADOPTED_K:
            raise RuntimeError(f"{site}: falta el k adoptado de {k_src}; correr antes {k_src}")
        k_grid = np.array([ADOPTED_K[k_src]])
    else:
        k_grid = np.linspace(*cfg["k_rng"], N_K[site])
    z0_grid = np.geomspace(*cfg["z0_rng"], N_Z0[site])
    n_runs = len(k_grid) * len(z0_grid)
    print(f"  {F['nt']} h | {n_runs} corridas | {len(stakes)} lecturas\n{'=' * 70}")

    rmse_map = np.full((len(z0_grid), len(k_grid)), np.nan)
    ok_map = np.zeros_like(rmse_map, dtype=bool)
    fill_map = np.full_like(rmse_map, np.nan)
    t0, run = time.time(), 0
    for j, z0 in enumerate(z0_grid):
        for i, k in enumerate(k_grid):
            cum_min, cum_max = gap_band(F, simulate_debris(F, cfg, k, z0))
            rmse, ok, detail = evaluate(F, cum_min, cum_max, stakes)
            rmse_map[j, i], ok_map[j, i] = rmse, ok
            fill_map[j, i] = cum_max[-1] - cum_min[-1]
            rows_deb += [{"site": site, "z0": z0, "k": k, "k_fijo_de": k_src or "", "albedo": np.nan,
                          "rmse_sitio": rmse, "aceptable_sitio": ok,
                          "gap_extra_total": fill_map[j, i], **d} for d in detail]
            run += 1
            if run == 1 or run % max(1, n_runs // 10) == 0:
                s_run = (time.time() - t0) / run
                print(f"    {run:4d}/{n_runs} | {s_run:5.1f} s/corrida | "
                      f"~{s_run * (n_runs - run) / 60:5.1f} min restantes")

    # D19.3: menor RMSE entre las aceptables; D19.4: si no hay, menor RMSE
    pool = np.where(ok_map, rmse_map, np.nan) if ok_map.any() else rmse_map
    j_opt, i_opt = np.unravel_index(np.nanargmin(pool), rmse_map.shape)
    ADOPTED_K[site] = float(k_grid[i_opt])
    jj, ii = np.where(ok_map)
    summary_deb.append({
        "site": site, "tipo": "detrito", "n_balizas": len(stakes), "k_fijo_de": k_src or "",
        "k_opt": k_grid[i_opt], "alb_opt": np.nan, "z0_opt": z0_grid[j_opt],
        "rmse_opt": rmse_map[j_opt, i_opt], "opt_aceptable": bool(ok_map[j_opt, i_opt]),
        "gap_extra_opt": fill_map[j_opt, i_opt],
        "n_aceptables": int(ok_map.sum()), "frac_acept": ok_map.mean(),
        "k_acc_min": k_grid[ii].min() if ok_map.any() else np.nan,
        "k_acc_max": k_grid[ii].max() if ok_map.any() else np.nan,
        "alb_acc_min": np.nan, "alb_acc_max": np.nan,
        "z0_acc_min": z0_grid[jj].min() if ok_map.any() else np.nan,
        "z0_acc_max": z0_grid[jj].max() if ok_map.any() else np.nan,
    })

    print(f"  Adoptado: k = {k_grid[i_opt]:.3f}, z0 = {z0_grid[j_opt]:.4f} m, "
          f"RMSE = {rmse_map[j_opt, i_opt]:.3f} | "
          f"{'aceptable' if ok_map[j_opt, i_opt] else 'SIN combinación aceptable (D19.4)'}")

    if k_src:   # k fijo: RMSE vs z0, aceptables marcados
        fig, ax = plt.subplots(figsize=(5.6, 4.0))
        ax.plot(z0_grid, rmse_map[:, 0], "-o", color="0.3", ms=4)
        ax.plot(z0_grid[ok_map[:, 0]], rmse_map[ok_map[:, 0], 0], "o", color="#1b9e77",
                ms=6, label="aceptable (D19.2)")
        ax.plot(z0_grid[j_opt], rmse_map[j_opt, 0], "*", color='#c0714f', markersize=15,
                markeredgecolor='black', markeredgewidth=0.6,
                label=f"adoptado: z0 = {z0_grid[j_opt]:.4f}")
        ax.set_xscale("log")
        ax.set_xlabel(r"$z_0$ (m)")
        ax.set_ylabel("RMSE, serie rellenada (m w.e.)")
        ax.set_title(f"{site}: k = {k_grid[0]:.3f} (de {k_src})")
        ax.legend(frameon=False, loc="best")
        plt.tight_layout()
        path = os.path.join(OUT_DIR, f"barrido_detrito_k_z0_mapa_rmse_{site}.png")
        plt.savefig(path, dpi=300)
        plt.show()
        print(f"  Figura: {path}")
        continue

    # Mapa de RMSE con la región aceptable (rayada) y el adoptado (estrella)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    KK, ZZ = np.meshgrid(k_grid, z0_grid)
    pc = ax.pcolormesh(KK, ZZ, rmse_map, cmap="viridis_r", shading="auto")
    fig.colorbar(pc, ax=ax, label="RMSE, serie rellenada (m w.e.)")
    if 0 < ok_map.sum() < ok_map.size:
        ax.contour(KK, ZZ, ok_map.astype(float), levels=[0.5], colors="white", linewidths=1.8)
    if ok_map.any():
        ax.contourf(KK, ZZ, ok_map.astype(float), levels=[0.5, 1.5], colors="none",
                    hatches=["///"])
    ax.plot(k_grid[i_opt], z0_grid[j_opt], "*", color='#c0714f', markersize=15,
            markeredgecolor='black', markeredgewidth=0.6,
            label=f"adoptado: k = {k_grid[i_opt]:.3f}, z0 = {z0_grid[j_opt]:.4f}")
    ax.set_yscale("log")
    ax.set_xlabel(r"$k$ (W m$^{-1}$ K$^{-1}$)")
    ax.set_ylabel(r"$z_0$ (m)")
    ax.set_title(f"{site}: región aceptable")
    ax.legend(frameon=False, loc="best")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, f"barrido_detrito_k_z0_mapa_rmse_{site}.png")
    plt.savefig(path, dpi=300)
    plt.show()
    print(f"  Figura: {path}")

df_deb = pd.DataFrame(rows_deb)
df_deb_sum = pd.DataFrame(summary_deb)
if len(df_deb_sum):
    df_deb.to_csv(os.path.join(OUT_DIR, "barrido_detrito_k_z0_todas_las_combinaciones.csv"),
                  index=False)
    df_deb_sum.to_csv(os.path.join(OUT_DIR, "barrido_detrito_k_z0_resumen_por_sitio.csv"),
                      index=False)
    print("\nDetrito: valor adoptado (D19.3) y región aceptable (D19.2) por sitio")
    print(df_deb_sum[["site", "k_fijo_de", "k_opt", "z0_opt", "rmse_opt", "opt_aceptable", "n_aceptables",
                      "k_acc_min", "k_acc_max", "z0_acc_min", "z0_acc_max"]]
          .to_string(index=False, float_format="%.4f"))


# %% 3. BARRIDO DE HIELO: z0 (albedo fijo)
rows_ice, summary_ice, curves = [], [], {}
for site, cfg in ICE_SITES.items():
    print(f"\n{'=' * 70}\n  {site}: hielo, z0 (albedo fijo = {cfg['albedo_i']})")
    stakes = stakes_of(site)
    if stakes is None:
        continue
    F = load_forcing(cfg, stakes['start_date'].min(),
                     stakes['end_date'].max() + pd.Timedelta(days=1))
    z0_grid = np.geomspace(min(cfg["z0_rng"]), max(cfg["z0_rng"]), N_Z0[site])
    sf = pd.DataFrame({'d': pd.DatetimeIndex(F["dates"]), 's': F["snow"]})
    sf['season'] = [season_of(t) for t in sf['d']]
    print("  Horas sin nieve por temporada: " + " | ".join(
        f"{s}: {int((g_['s'] == 0).sum())}" for s, g_ in sf.groupby('season')))
    print(f"  {F['nt']} h | {len(z0_grid)} corridas\n{'=' * 70}")

    rmse_g = np.full(len(z0_grid), np.nan)
    ok_g = np.zeros(len(z0_grid), dtype=bool)
    subl_g = np.full(len(z0_grid), np.nan)
    t0 = time.time()
    for j, z0 in enumerate(z0_grid):
        cum, tot_m, tot_s = simulate_ice(F, cfg, z0)
        cum_min, cum_max = gap_band(F, cum)
        rmse, ok, detail = evaluate(F, cum_min, cum_max, stakes)
        fsubl = tot_s / (tot_m + tot_s) if (tot_m + tot_s) else np.nan
        ok = ok and fsubl <= SUBL_MAX                      # D19.2 + D17.1
        rmse_g[j], ok_g[j], subl_g[j] = rmse, ok, fsubl
        rows_ice += [{"site": site, "z0": z0, "albedo": cfg["albedo_i"],
                      "melt_total": tot_m, "subl_total": tot_s, "frac_subl": fsubl,
                      "rmse_sitio": rmse, "aceptable_sitio": ok, **d} for d in detail]
        if j == 0 or (j + 1) % 5 == 0:
            print(f"    {j + 1:3d}/{len(z0_grid)} | z0 = {z0:.4f} | RMSE = {rmse:.3f} | "
                  f"subl = {100 * fsubl:.0f} % | {'aceptable' if ok else '--'} | "
                  f"{(time.time() - t0) / (j + 1):.1f} s/corrida")

    # D19.3: menor RMSE entre las aceptables. D19.4: si no hay, menor RMSE con
    # sublimación <= SUBL_MAX, marcado como no aceptable.
    plaus_g = subl_g <= SUBL_MAX
    pool = ok_g if ok_g.any() else plaus_g
    j_ad = int(np.nanargmin(np.where(pool, rmse_g, np.nan)))
    j_glob = int(np.nanargmin(rmse_g))
    curves[site] = {"z0": z0_grid, "rmse": rmse_g, "subl": subl_g, "j_ad": j_ad}

    summary_ice.append({
        "site": site, "albedo": cfg["albedo_i"],
        "z0_opt": z0_grid[j_ad], "rmse_opt": rmse_g[j_ad], "subl_opt": subl_g[j_ad],
        "opt_aceptable": bool(ok_g[j_ad]),
        "n_aceptables": int(ok_g.sum()),
        "z0_acc_min": z0_grid[ok_g].min() if ok_g.any() else np.nan,
        "z0_acc_max": z0_grid[ok_g].max() if ok_g.any() else np.nan,
        "z0_rmse_min_sin_tope": z0_grid[j_glob], "rmse_min_sin_tope": rmse_g[j_glob],
        "subl_rmse_min_sin_tope": subl_g[j_glob],
    })
    print(f"\n  Adoptado: z0 = {z0_grid[j_ad]:.4f} m | RMSE = {rmse_g[j_ad]:.3f} | "
          f"subl = {100 * subl_g[j_ad]:.0f} % | "
          + (f"aceptable; rango aceptable {z0_grid[ok_g].min():.4f}-{z0_grid[ok_g].max():.4f} m"
             if ok_g.any() else
             f"SIN combinación aceptable (D19.4): menor RMSE con subl <= {SUBL_MAX:.0%}"))

# Figura del manuscrito: RMSE (eje izquierdo) y sublimación (eje derecho) vs z0
SITE_COLORS = {"4500_I": '#2166AC', "4600_I": '#67A9CF'}
SITE_LS = {"4500_I": '-', "4600_I": '--'}
cm_in = 1 / 2.54
fig, ax = plt.subplots(figsize=(8.6 * cm_in, 7.4 * cm_in))
ax2 = ax.twinx()
for site, c in curves.items():
    col = SITE_COLORS[site]
    ax.plot(c["z0"], c["rmse"], SITE_LS[site], color=col, lw=1.4, zorder=3)
    j = c["j_ad"]                                              # valor adoptado (D19.3/D19.4)
    ax.plot(c["z0"][j], c["rmse"][j], '^', mfc=col, mec='black', mew=0.7, ms=7, zorder=5)
    ax2.plot(c["z0"], 100 * c["subl"], SITE_LS[site], color="grey", lw=0.8, alpha=0.55, zorder=2)
ax.set_xscale('log')
ax.set_xlim(right=0.15)
ax.set_xlabel(r'$z_0$ (m)', fontsize=8)
ax.set_ylabel('RMSE (m w.e.)', fontsize=8)
ax.tick_params(labelsize=7)
ax2.tick_params(axis='y', colors='grey', labelsize=7)
ax2.set_ylabel('Sublimation (% of ablation)', color='grey', fontsize=8,
               rotation=270, labelpad=1, va='bottom')
ax.legend(handles=[
    Line2D([], [], color=SITE_COLORS["4500_I"], ls='-', lw=1.4, label='4500-I'),
    Line2D([], [], color=SITE_COLORS["4600_I"], ls='--', lw=1.4, label='4600-I'),
    Line2D([], [], marker='^', ls='', mfc='white', mec='black', mew=0.7, ms=6,
           label=r'Optimized $z_0$')],
    frameon=False, fontsize=7, loc='upper right', handlelength=1.5, labelspacing=0.5)
plt.tight_layout()
path = os.path.join(OUT_DIR, "barrido_hielo_z0_figura.png")
plt.savefig(path, dpi=300, bbox_inches='tight')
plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
plt.show()
print(f"Figura: {path}")

df_ice = pd.DataFrame(rows_ice)
df_ice_sum = pd.DataFrame(summary_ice)
df_ice.to_csv(os.path.join(OUT_DIR, "barrido_hielo_z0_todos_los_valores.csv"), index=False)
df_ice_sum.to_csv(os.path.join(OUT_DIR, "barrido_hielo_z0_resumen_por_sitio.csv"), index=False)
print("\nHielo: valor adoptado (D19.3/D19.4) y rango aceptable (D19.2) por sitio")
print(df_ice_sum.to_string(index=False, float_format="%.4f"))


# %% 4. TABLA S4: ENVOLVENTE DE EQUIFINALIDAD
# Para cada sitio: ablación medida en la última lectura, su error y la
# envolvente de la ablación simulada en esa lectura entre las combinaciones
# aceptables (D19.2; en hielo incluye sublimación <= SUBL_MAX). Un sitio sin
# combinación aceptable (D19.4) se informa sin envolvente. ENV = "mid" (D25.1)
# usa la estimación central (serie rellenada, D13.1), la misma que decide la
# aceptación (D19.2): la envolvente queda dentro de obs +- err por construcción.
# "fan" (banda de vacíos, sim_min a sim_max) era el criterio anterior a D19.2.
CSV_DEB = os.path.join(OUT_DIR, "barrido_detrito_k_z0_todas_las_combinaciones.csv")
CSV_ICE = os.path.join(OUT_DIR, "barrido_hielo_z0_todos_los_valores.csv")
OUT_CSV = os.path.join(OUT_DIR, "barrido_tabla_S4_equifinalidad.csv")
ORDER = ["4400_DC", "4500_DC", "4500_T", "4600_T", "4500_I", "4600_I"]
ENV = "mid"                  # "mid" | "fan" (D25.1)


def _as_bool(s):
    """Los booleanos guardados en CSV vuelven como texto."""
    return s.astype(str).str.lower().isin(["true", "1"])


def envelope(df, combo_cols, subl_cap=None):
    """Envolvente por sitio en la última lectura, sobre las combinaciones aceptables."""
    df = df.copy()
    df['end_date'] = pd.to_datetime(df['end_date'])
    acc = df[_as_bool(df['aceptable_sitio'])]
    if subl_cap is not None and 'frac_subl' in acc.columns:
        acc = acc[acc['frac_subl'] <= subl_cap]
    key = ['site'] + [c for c in combo_cols if c in acc.columns]
    last = acc.loc[acc.groupby(key, dropna=False)['end_date'].idxmax()]
    out = {}
    for site, g_ in last.groupby('site'):
        lo = g_['sim_min'].min() if ENV == "fan" else g_['sim_mid'].min()
        hi = g_['sim_max'].max() if ENV == "fan" else g_['sim_mid'].max()
        out[site] = dict(measured=float(g_['obs'].iloc[0]), err=float(g_['err'].iloc[0]),
                         env_lo=float(lo), env_hi=float(hi), n=len(g_))
    return out


deb = pd.read_csv(CSV_DEB)
ice = pd.read_csv(CSV_ICE)
rows = {}
rows.update(envelope(deb, ['z0', 'k', 'albedo']))
rows.update(envelope(ice, ['z0', 'albedo'], subl_cap=SUBL_MAX))
recs = []
for s in ORDER:
    if s not in rows:
        last = pd.concat([deb, ice])
        last = last[last['site'] == s]
        if len(last) == 0:
            print(f"Falta {s} en los CSV de los barridos")
            continue
        last = last[pd.to_datetime(last['end_date']) == pd.to_datetime(last['end_date']).max()].iloc[0]
        recs.append({
            "Site": s.replace('_', '-'),
            "Measured ablation (m w.e.)": f"{last['obs']:.2f}",
            "Measurement uncertainty (± m w.e.)": f"±{last['err']:.2f}",
            "Measurement uncertainty (%)": f"{100 * last['err'] / last['obs']:.1f}",
            "Equifinality envelope (m w.e.)": "no acceptable combination",
            "Equifinality envelope (%)": "",
        })
        continue
    r = rows[s]
    recs.append({
        "Site": s.replace('_', '-'),
        "Measured ablation (m w.e.)": f"{r['measured']:.2f}",
        "Measurement uncertainty (± m w.e.)": f"±{r['err']:.2f}",
        "Measurement uncertainty (%)": f"{100 * r['err'] / r['measured']:.1f}",
        "Equifinality envelope (m w.e.)": f"{r['env_lo']:.3f}\u2013{r['env_hi']:.3f}",
        "Equifinality envelope (%)": f"{100 * (r['env_hi'] - r['env_lo']) / r['measured']:.0f}",
    })
table_s3 = pd.DataFrame(recs)
print(f"\nTabla S4 (envolvente = '{ENV}'; aceptables según D19.2)")
print(table_s3.to_string(index=False))
table_s3.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
