# -*- coding: utf-8 -*-
"""
gapfill.py

Relleno de vacíos de forzante en las series de ablación de PYDEB
(decisión D13.1).

El modelo no corre en las horas sin forzante, así que esas horas no aportan
ablación. Este módulo las rellena a escala diaria con la ablación típica de los
días completos del MISMO régimen dentro de una ventana de +-GAP_WINDOW_DAYS:

  * Días sin nieve (hielo o detrito): se rellena la ablación de la superficie
    (hielo: fusión + sublimación - deposición; detrito: fusión bajo detrito)
    con la media de los días completos sin nieve de la ventana.
  * Días con nieve: la ablación de la superficie es 0 (el modelo no funde hielo
    ni detrito bajo nieve). Se rellena la fusión potencial de nieve con la media
    de los días completos con nieve de la ventana.

En un día incompleto el relleno es max(típico - parcial, 0): nunca se resta lo
que el modelo ya calculó con las horas válidas. Día incompleto = menos de 24 h
válidas. Día con nieve = al menos GAP_SNOW_FRAC de sus horas con
snow_presence = 1. Si en la ventana hay menos de GAP_MIN_DAYS días completos
del régimen, el día no se rellena (queda informado como sin relleno).

Lo usan DEBruncode.py y los scripts de calibración y sensibilidad de scripts/.
"""

import numpy as np
import pandas as pd

GAP_WINDOW_DAYS     = 15    # ventana +- días
GAP_MIN_HOURS_VALID = 24    # día incompleto si tiene menos horas válidas
GAP_SNOW_FRAC       = 0.5   # día con nieve si >= 50 % de sus horas tienen nieve
GAP_MIN_DAYS        = 5     # días completos del régimen requeridos en la ventana


def fill_daily_gaps(daily, gap_day, target_day,
                    window_days=GAP_WINDOW_DAYS, min_days=GAP_MIN_DAYS):
    """
    Relleno diario de un régimen.

    daily      : pd.Series diaria (índice de fechas) con la suma del modelo en
                 las horas válidas de cada día.
    gap_day    : booleano por día; True si el día tiene menos de 24 h válidas.
    target_day : booleano por día; True en los días del régimen que se
                 rellena (sin nieve para hielo/detrito, con nieve para nieve).

    Devuelve una pd.Series diaria con el relleno (>= 0; 0 fuera de los días
    incompletos del régimen o donde no hay días típicos suficientes).
    """
    daily = pd.Series(np.asarray(daily, float), index=pd.DatetimeIndex(daily.index))
    gap = np.asarray(gap_day, bool)
    tgt = np.asarray(target_day, bool)
    complete_same_regime = daily.where(~gap & tgt)
    typical = (complete_same_regime
               .rolling(f"{2 * window_days + 1}D", center=True, min_periods=min_days)
               .mean())
    fill = (typical - daily).clip(lower=0.0)
    return fill.where(gap & tgt, 0.0).fillna(0.0)


def days_without_typical(daily, gap_day, target_day,
                         window_days=GAP_WINDOW_DAYS, min_days=GAP_MIN_DAYS):
    """Días incompletos del régimen que no se pudieron rellenar (sin típico)."""
    daily = pd.Series(np.asarray(daily, float), index=pd.DatetimeIndex(daily.index))
    gap = np.asarray(gap_day, bool)
    tgt = np.asarray(target_day, bool)
    typical = (daily.where(~gap & tgt)
               .rolling(f"{2 * window_days + 1}D", center=True, min_periods=min_days)
               .mean())
    return pd.Series(gap & tgt & typical.isna().to_numpy(), index=daily.index)


def fill_to_hours(fill_daily, valid_hours, hours_index):
    """
    Reparte el relleno diario por partes iguales entre las horas faltantes de
    cada día. Devuelve (relleno horario, hora faltante: bool).
    """
    hours = pd.DatetimeIndex(hours_index)
    missing = pd.Series(~hours.isin(pd.DatetimeIndex(valid_hours)), index=hours)
    day = hours.normalize()
    n_missing = missing.groupby(day).transform("sum").astype(float)
    per_hour = pd.Series(pd.Series(fill_daily).reindex(day).to_numpy(), index=hours)
    per_hour = (per_hour / n_missing.replace(0.0, np.nan)).where(missing, 0.0)
    return per_hour.fillna(0.0), missing
