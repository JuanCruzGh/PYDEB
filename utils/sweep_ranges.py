# -*- coding: utf-8 -*-
"""
sweep_ranges.py

Lector de la tabla única de rangos de barrido, sweep_parameters_range.csv
(misma carpeta). Todos los barridos y figuras de sensibilidad toman de acá los
límites y la grilla de k_d, z_0_d y albedo_i (decisión D16.1). Para cambiar un rango se edita solo el CSV.

Columnas del CSV: site, parameter, low, high, percentile_low, percentile_high,
n_grid, spacing (linear | log), source, note.
"""

import os

import numpy as np
import pandas as pd

SWEEP_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "sweep_parameters_range.csv")


def load_table():
    """
    Tabla completa de rangos. Acepta coma o punto y coma como separador y coma
    decimal (formatos que deja Excel al guardar el CSV).
    """
    t = pd.read_csv(SWEEP_CSV, sep=None, engine="python", encoding="utf-8-sig")
    for col in ("low", "high"):
        t[col] = pd.to_numeric(t[col].astype(str).str.replace(",", ".", regex=False))
    t["n_grid"] = t["n_grid"].astype(int)
    return t


def _row(site, parameter):
    t = load_table()
    r = t[(t["site"] == site) & (t["parameter"] == parameter)]
    if len(r) != 1:
        raise KeyError(f"{site} / {parameter}: {len(r)} filas en {SWEEP_CSV}")
    return r.iloc[0]


def param_range(site, parameter):
    """(low, high) de un parámetro en un sitio."""
    r = _row(site, parameter)
    return float(r["low"]), float(r["high"])


def n_grid(parameter, site=None):
    """Cantidad de valores de la grilla de un parámetro. Sin sitio, exige que sea
    la misma en todos los sitios de la tabla."""
    if site is not None:
        return int(_row(site, parameter)["n_grid"])
    t = load_table()
    n = t.loc[t["parameter"] == parameter, "n_grid"].unique()
    if len(n) != 1:
        raise ValueError(f"{parameter}: n_grid distinto entre sitios ({list(n)}); indicar el sitio")
    return int(n[0])


def grid(site, parameter, n=None):
    """Grilla del barrido (lineal o logarítmica, según la tabla)."""
    r = _row(site, parameter)
    n = int(r["n_grid"]) if n is None else int(n)
    lo, hi = float(r["low"]), float(r["high"])
    if r["spacing"] == "log":
        return np.geomspace(lo, hi, n)
    return np.linspace(lo, hi, n)


def ranges(parameter):
    """{sitio: (low, high)} de un parámetro, para todos los sitios de la tabla."""
    t = load_table()
    t = t[t["parameter"] == parameter]
    return {s: (float(lo), float(hi)) for s, lo, hi in zip(t["site"], t["low"], t["high"])}
