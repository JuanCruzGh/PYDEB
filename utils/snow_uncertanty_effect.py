# -*- coding: utf-8 -*-
"""
snow_uncertanty_effect.py

Incertidumbre de la serie de nieve ANDESMAG y su efecto en la ablación del
glaciar simulada con PYDEB (D22.1). Datos de las Figs. S9 y S11 del
suplemento, que dibuja plots_supplementary.py, y de las cifras de ablación por
años hidrológicos del texto principal (Sect. 4.4).

Monte Carlo del muestreo temporal, por sitio (D22.2)
  Cada día con escena ANDESMAG conserva su estado. Entre dos escenas con
  estado distinto, la fecha del cambio se sortea uniforme dentro del
  intervalo; entre escenas con el mismo estado se mantiene ese estado. Antes de
  la primera escena del período vale el estado de la serie completa.
  El error de clasificación de las escenas no se propaga: se informa aparte
  con la validación contra los HOBO (snow_days_andesmag.py, celda 6). Las tasas
  medidas con dos sensores puntuales sobre detrito grueso no se transfieren a
  los demás sitios (D22.2).
  La serie de referencia es la de forcings_v2 (regla D9.2 con c1 >= 10 %,
  D9.5); el script verifica que la reconstruye día por día.

Propagación al modelo
  - N_RUNS realizaciones por sitio (100, D22.1), elegidas al azar entre las
    M_SERIES series, se corren con el forzante de forcings_v2 y los parámetros
    de config.py (D20.1); solo cambia snow_presence.
  - Ablación del glaciar = fusión del hielo (o bajo el detrito) + sublimación
    neta del hielo, sin la nieve. Simulación idéntica a sweep_parameters.py y
    DEBruncode.py: bajo nieve no hay ablación del glaciar y el perfil del
    detrito se reinicia.
  - Se simula todo el período de DEBruncode.py (DATE_START a DATE_END) y se
    informa el total de los años hidrológicos 2023/24 y 2024/25 (abril a marzo;
    D26.2), con los días incompletos rellenados (gapfill.py, D13.1) usando la
    nieve de cada realización para separar los días con y sin nieve. Los días
    con nieve de nov-abr también se cuentan en esos dos años.
  - Cada corrida también se suma en el período de la baliza (Fig. S11): de la
    instalación a la última lectura, ambos días incluidos, como en la Fig. 2 y
    el RMSE de la Tabla 4. En 4500-DC (instalada el 2023-02-20) empieza en
    DATE_START.
  - Control: la corrida con la nieve de referencia tiene que reproducir el
    total de todo el período y el del período de la baliza de
    outputs/pydeb_runs/ablation_filled_<sitio>.csv.
  - IC95 = percentiles 2.5 y 97.5 de las N_RUNS corridas. Convergencia: se
    compara con el IC95 de las primeras N_RUNS / 2.

Celdas
    0. Configuración: rutas, módulos del modelo, constantes y opciones.
    1. Funciones: realizaciones de nieve, forzantes, simulación y ablación.
    2. Realizaciones y días con nieve de nov-abr (M_SERIES por sitio).
    3. Propagación al modelo (N_RUNS por sitio; ~1.5 h)   -> CSV
Este script solo escribe datos; las figuras están en plots_supplementary.py.

Salidas (outputs/snow_uncertanty_effect/):
    mc_dias_nieve_novabr.csv          días con nieve nov-abr: referencia, MC e IC95
    mc_dias_nieve_draws.csv           días con nieve nov-abr de cada realización
    mc_ablacion_corridas.csv          ablación del glaciar de cada corrida
    ic95_ablacion_nieve.csv           referencia, mediana, IC95 y convergencia
"""

# %% 0. CONFIGURACIÓN
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del paquete
PYDEB_DIR = os.path.join(ROOT, "scripts", "PYDEB_rev1")
INPUT_DIR = os.path.join(ROOT, "datasets", "forcings_v2")
SNOW_DIR  = os.path.join(ROOT, "outputs", "snow_days_andesmag")     # snow_days_andesmag.py
SNOW_CSV  = os.path.join(SNOW_DIR, "serie_nieve_diaria.csv")
RUNS_DIR  = os.path.join(ROOT, "outputs", "pydeb_runs")              # DEBruncode.py
OUT_DIR   = os.path.join(ROOT, "outputs", "snow_uncertanty_effect")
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
FAST_TEST  = False                   # True: 200 series y 4 corridas por sitio, para probar
DATE_START = pd.Timestamp("2023-02-22")   # período de DEBruncode.py
DATE_END   = pd.Timestamp("2026-02-28")
ABLATION_MONTHS = (11, 12, 1, 2, 3, 4)
# Años hidrológicos de las cifras (abril a marzo; D26.2)
HYDRO_YEARS = {"2023/24": (pd.Timestamp("2023-04-01"), pd.Timestamp("2024-04-01")),
               "2024/25": (pd.Timestamp("2024-04-01"), pd.Timestamp("2025-04-01"))}
# Período de cada baliza (Fig. S11): de la instalación a la última lectura
STAKES_XLSX = os.path.join(ROOT, "datasets", "ablation_stakes_v1.xlsx")
_stakes = pd.read_excel(STAKES_XLSX)
_stakes["site"] = _stakes["site"].str.replace(r"_C$", "", regex=True)
STAKE_PERIOD = {s: (pd.to_datetime(g["start_date"]).min().normalize(),
                    pd.to_datetime(g["end_date"]).max().normalize())
                for s, g in _stakes.groupby("site")}
M_SERIES = 200 if FAST_TEST else 10000    # realizaciones de la serie de nieve
N_RUNS   = 4 if FAST_TEST else 100        # corridas de PYDEB por sitio (D22.1)
SEED     = 42
SITES_ALL = ["4400_DC", "4500_DC", "4500_T", "4600_T", "4500_I", "4600_I"]
SITE_COLORS = {"4400_DC": '#bf812d', "4500_DC": '#6e4007',
               "4500_T": "silver",   "4600_T": "grey",
               "4500_I": '#35978f',  "4600_I": '#005046'}

rng = np.random.default_rng(SEED)


# %% 1. FUNCIONES: REALIZACIONES, FORZANTES, SIMULACIÓN Y ABLACIÓN
def forward_series(obs_idx, obs_state, n_days):
    """Serie de referencia: último estado observado hacia adelante, primero hacia atrás."""
    daily = np.empty(n_days, np.int8)
    daily[:obs_idx[0]] = obs_state[0]
    for i in range(len(obs_idx) - 1):
        daily[obs_idx[i]:obs_idx[i + 1]] = obs_state[i]
    daily[obs_idx[-1]:] = obs_state[-1]
    return daily


def realizations(base, obs_idx, obs_state, m):
    """
    Matriz (n_días x m) de series diarias de nieve. Parte de la serie de
    referencia y, en cada intervalo entre escenas con estado distinto, sortea
    uniforme cuántos días mantienen el estado anterior (0 a todo el intervalo).
    """
    out = np.repeat(base[:, None], m, axis=1)
    for i in range(len(obs_idx) - 1):
        a, b = obs_idx[i], obs_idx[i + 1]
        gap = b - a - 1
        if gap > 0 and obs_state[i] != obs_state[i + 1]:
            keep = np.arange(gap)[:, None] < rng.integers(0, gap + 1, size=m)[None, :]
            out[a + 1:b] = np.where(keep, obs_state[i], obs_state[i + 1])
    return out


def load_forcing(cfg):
    """
    Forzantes de un sitio en DATE_START-DATE_END, como arreglos para la
    simulación (igual que sweep_parameters.py). 'day' = índice de cada hora en
    el calendario diario CAL.
    """
    data = pd.read_csv(os.path.join(INPUT_DIR, cfg["meteo_file"]),
                       na_values=['NaN', 'NA', 'null', '', ' ', 'nan', 'N/A'])
    data['date'] = pd.to_datetime(data['date'])
    data = data[(data['date'] >= DATE_START) & (data['date'] <= DATE_END)].copy()
    data = data.dropna(subset=CRITICAL_VARS).reset_index(drop=True)
    data['r_mm'] = data['r_mm'].fillna(0.0)
    data['rh_sfc_per'] = data['rh_sfc_per'].clip(upper=100.0).fillna(100.0)

    dates = data['date'].values
    T_a_C = data['t_a_k'].to_numpy(float) - 273.15
    p_a = data['p_a_pa'].to_numpy(float)
    e_s = 610.8 * np.exp(17.27 * T_a_C / (237.3 + T_a_C))
    e_a = data['rh_a_per'].to_numpy(float) * e_s / 100.0
    q_a = 0.622 * e_a / (p_a - 0.378 * e_a)
    dt_h = np.diff(dates).astype('timedelta64[s]').astype(float) / 3600.0
    hours_valid = (pd.Series(1.0, index=pd.DatetimeIndex(dates))
                   .resample('D').count().reindex(CAL, fill_value=0))
    return {"dates": dates, "T_a_C": T_a_C,
            "Sdown": data['sdown_wm2'].to_numpy(float),
            "Ldown": data['ldown_wm2'].to_numpy(float),
            "u": data['u_ms'].to_numpy(float), "q_a": q_a,
            "RH_sfc": data['rh_sfc_per'].to_numpy(float),
            "r_ms": data['r_mm'].to_numpy(float) / (1000.0 * timestep),
            "p_a": p_a, "snow_ref": data['snow_presence'].fillna(0).astype(int).to_numpy(),
            "reset": np.concatenate([[False], dt_h > 3.0]),   # vacío > 3 h
            "nt": len(data),
            "day": (data['date'].dt.normalize() - CAL[0]).dt.days.to_numpy(),
            "gap_day": (hours_valid < GAP_MIN_HOURS_VALID).values}


def simulate_debris(F, cfg, snow):
    """Fusión bajo detrito acumulada (m w.e.); bajo nieve no hay fusión y el perfil se reinicia."""
    k_d, z_0_d = cfg["k_d"], cfg["z_0_d"]
    T_s_in = float(F["T_a_C"][0])
    T_d_in = np.linspace(T_s_in, T_f, N, dtype=np.float64)[:-1]
    cum, cum_arr = 0.0, np.empty(F["nt"])
    for t in range(F["nt"]):
        Ta = float(F["T_a_C"][t])
        if F["reset"][t] or snow[t] == 1:
            T_s_in = Ta
            T_d_in = np.linspace(Ta, T_f, N, dtype=np.float64)[:-1]
        if snow[t] != 1:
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


def simulate_ice(F, cfg, snow):
    """Ablación de hielo acumulada = fusión + sublimación - deposición (m w.e.; D11.1)."""
    cum_arr = np.empty(F["nt"])
    cum = 0.0
    for t in range(F["nt"]):
        if snow[t] != 1:
            res = CleanIceModel(
                timestep, float(F["Sdown"][t]), float(F["Ldown"][t]),
                float(F["T_a_C"][t]), float(F["u"][t]), float(F["q_a"][t]),
                float(F["r_ms"][t]), cfg["albedo_i"], cfg["epsilon_i"], cfg["z_0_d"],
                g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                rho_w, c_w, c_ad, rho_i, T_f, float(F["p_a"][t]), z_a)
            L_eff = L_s if float(res[1]) < T_f else L_v
            cum += float(res[0]) - float(res[6]) * timestep / L_eff / 1000.0
        cum_arr[t] = cum
    return cum_arr


def glacier_ablation(F, cfg, snow_daily):
    """
    Ablación diaria del glaciar (m w.e. d-1, arreglo sobre CAL) con una serie
    diaria de nieve (0/1 en CAL). Días incompletos rellenados con gapfill.py (D13.1).
    """
    snow = snow_daily[F["day"]]
    sim = simulate_ice if cfg["d"] == 0.0 else simulate_debris
    cum = sim(F, cfg, snow)
    daily = (pd.Series(np.diff(cum, prepend=0.0), index=pd.DatetimeIndex(F["dates"]))
             .resample('D').sum().reindex(CAL, fill_value=0.0))
    fill = fill_daily_gaps(daily, F["gap_day"], snow_daily == 0).to_numpy()
    return daily.values + fill


# %% 2. REALIZACIONES Y DÍAS CON NIEVE DE NOV-ABR
snow_ref = pd.read_csv(SNOW_CSV, parse_dates=["date"]).set_index("date")
snow_ref = snow_ref.loc[DATE_START.normalize():DATE_END.normalize()]
CAL = snow_ref.index
in_hy = np.zeros(len(CAL), bool)
for _start, _end in HYDRO_YEARS.values():
    in_hy |= (CAL >= _start) & (CAL < _end)
in_season = CAL.month.isin(ABLATION_MONTHS) & in_hy     # nov-abr de los años hidrológicos

MC, day_rows, draw_rows = {}, [], []
for site in SITES_ALL:
    conf = snow_ref[f"conf_{site}"].to_numpy()
    state = snow_ref[f"snow_{site}"].to_numpy().astype(np.int8)
    obs_idx = np.flatnonzero(conf == "obs")
    obs_state = state[obs_idx]
    base = forward_series(obs_idx, obs_state, len(CAL))
    # La primera escena del período puede ser posterior a DATE_START: antes de
    # ella vale el estado que traía la serie completa (desde 2023-01-01).
    base[:obs_idx[0]] = state[:obs_idx[0]]
    assert (base == state).all(), f"{site}: la serie de referencia no se reconstruye"

    real = realizations(base, obs_idx, obs_state, M_SERIES)
    MC[site] = {"base": base, "real": real}

    days = real[in_season].sum(axis=0)
    wrong = (real[in_season] != base[in_season, None]).sum(axis=0)
    day_rows.append({"site": site, "dias_referencia": int(base[in_season].sum()),
                     "media_mc": days.mean(), "mediana_mc": np.median(days),
                     "ic95_bajo": np.percentile(days, 2.5), "ic95_alto": np.percentile(days, 97.5),
                     "dias_distintos_media": wrong.mean(),
                     "dias_distintos_ic95_bajo": np.percentile(wrong, 2.5),
                     "dias_distintos_ic95_alto": np.percentile(wrong, 97.5)})
    draw_rows.append(pd.DataFrame({"site": site, "realizacion": np.arange(M_SERIES),
                                   "dias_nieve_novabr": days}))
    print(f"  {site}: {len(obs_idx)} escenas, {M_SERIES} realizaciones", flush=True)

DAYS = pd.DataFrame(day_rows)
DAYS.to_csv(os.path.join(OUT_DIR, "mc_dias_nieve_novabr.csv"), index=False)
pd.concat(draw_rows).to_csv(os.path.join(OUT_DIR, "mc_dias_nieve_draws.csv"), index=False)
print("Días con nieve de nov-abr (años hidrológicos 2023/24 y 2024/25):")
print(DAYS.round(1).to_string(index=False))


# %% 3. PROPAGACIÓN AL MODELO
# Cada corrida se suma en dos períodos: los años hidrológicos (cifras del texto)
# y el período de la baliza (Fig. S11).
t0 = time.time()
run_rows, sum_rows = [], []
for site in SITES_ALL:
    cfg = SITES[site]
    F = load_forcing(cfg)
    assert (F["snow_ref"] == MC[site]["base"][F["day"]]).all(), f"{site}: nieve distinta de forcings_v2"
    # 4500-DC se instaló el 2023-02-20, antes de DATE_START: su período empieza
    # en DATE_START, igual que en la Fig. 2 y en la Tabla 4.
    st_start, st_end = STAKE_PERIOD[site]
    in_st = (CAL >= st_start) & (CAL <= st_end)

    # Control: la referencia reproduce DEBruncode.py (todo el período y el de la baliza)
    ref_daily = glacier_ablation(F, cfg, MC[site]["base"])
    a_ref, a_ref_total = float(ref_daily[in_hy].sum()), float(ref_daily.sum())
    a_ref_st = float(ref_daily[in_st].sum())
    deb = pd.read_csv(os.path.join(RUNS_DIR, f"ablation_filled_{site}.csv"),
                      parse_dates=["Fecha"]).set_index("Fecha")["ablation_m_we"]
    a_deb = float(deb.loc[DATE_START:DATE_END + pd.Timedelta(hours=23)].sum())
    a_deb_st = float(deb.loc[st_start:st_end + pd.Timedelta(hours=23)].sum())
    assert abs(a_ref_st - a_deb_st) < 1e-6, f"{site}: período de la baliza distinto de DEBruncode.py"

    pick = rng.choice(M_SERIES, size=N_RUNS, replace=False)
    abl, abl_st = np.empty(N_RUNS), np.empty(N_RUNS)
    for i, j in enumerate(pick):
        run_daily = glacier_ablation(F, cfg, MC[site]["real"][:, j])
        abl[i], abl_st[i] = run_daily[in_hy].sum(), run_daily[in_st].sum()
        run_rows.append({"site": site, "corrida": i, "realizacion": int(j),
                         "dias_nieve_novabr": int(MC[site]["real"][in_season, j].sum()),
                         "ablacion_glaciar_m_we": abl[i],
                         "ablacion_periodo_baliza_m_we": abl_st[i]})
    lo, med, hi = np.percentile(abl, [2.5, 50, 97.5])
    lo_h, hi_h = np.percentile(abl[:N_RUNS // 2], [2.5, 97.5])
    lo_s, med_s, hi_s = np.percentile(abl_st, [2.5, 50, 97.5])
    sum_rows.append({"site": site, "n_corridas": N_RUNS, "referencia": a_ref,
                     "control_total_referencia": a_ref_total, "control_total_debruncode": a_deb,
                     "mediana_mc": med, "ic95_bajo": lo, "ic95_alto": hi,
                     "ancho_ic95": hi - lo, "ancho_pct_referencia": 100 * (hi - lo) / a_ref,
                     "ic95_bajo_mitad": lo_h, "ic95_alto_mitad": hi_h,
                     "baliza_inicio": st_start.date(), "baliza_fin": st_end.date(),
                     "referencia_baliza": a_ref_st, "control_baliza_debruncode": a_deb_st,
                     "mediana_mc_baliza": med_s, "ic95_bajo_baliza": lo_s, "ic95_alto_baliza": hi_s})
    print(f"  {site}: control período completo {a_ref_total:.3f} (DEBruncode {a_deb:.3f}) | "
          f"años hidrológicos: referencia {a_ref:.3f}, IC95 {lo:.3f}-{hi:.3f} | "
          f"baliza {st_start:%Y-%m-%d} a {st_end:%Y-%m-%d}: referencia {a_ref_st:.3f}, "
          f"IC95 {lo_s:.3f}-{hi_s:.3f} | {(time.time() - t0) / 60:.1f} min", flush=True)

ABL = pd.DataFrame(sum_rows)
# Control de reproducción: con la misma semilla, los años hidrológicos tienen
# que coincidir con la salida incluida en el paquete.
_prev_csv = os.path.join(OUT_DIR, "ic95_ablacion_nieve.csv")
if os.path.exists(_prev_csv) and not FAST_TEST:
    _cols = ["referencia", "mediana_mc", "ic95_bajo", "ic95_alto"]
    _prev = pd.read_csv(_prev_csv).set_index("site").loc[SITES_ALL, _cols]
    _same = np.allclose(_prev, ABL.set_index("site").loc[SITES_ALL, _cols], rtol=0, atol=1e-9)
    print("Años hidrológicos: " + ("idénticos a la salida anterior." if _same else
          "DISTINTOS de la salida anterior: revisar antes de usar las cifras."))
pd.DataFrame(run_rows).to_csv(os.path.join(OUT_DIR, "mc_ablacion_corridas.csv"), index=False)
ABL.to_csv(os.path.join(OUT_DIR, "ic95_ablacion_nieve.csv"), index=False)
print("Ablación del glaciar (m w.e.) por incertidumbre de la nieve:")
print(ABL.round(3).to_string(index=False))
