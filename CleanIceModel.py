# -*- coding: utf-8 -*-
"""
CleanIceModel.py
----------------
Energy-balance model for bare ice and snow surfaces.

Follows the bare-ice scheme of Reid & Brock (2010, MATLAB original), with
these documented deviations:

A  Sub-freezing surface temperature. The original fixes T_s = T_f every
   timestep. Here, when the total flux at T_f is negative, T_s is solved by
   bisection until the energy balance closes (F(T_s) decreases with T_s),
   bounded at T_COLD_MIN (-40 degC). Melt is evaluated from the flux at T_f,
   as in the original; the diagnosed fluxes, T_s and the sublimation of cold
   hours are those of the converged T_s.
B  Melt is converted to m w.e. with rho_w (rho_i is kept in the signature for
   compatibility but not used).
C  Latent heat by phase (D11.1): L_s with the surface below T_f, L_v at the
   melting point.
D  Extended return tuple with the flux components (see below).

Dependencies: Lup, H, Lat, P and config (same directory).
"""

from Lup import Lup
from H   import H
from Lat import Lat
from P   import P
from config import CONSTANTS as _CONSTANTS

# L_s por defecto (D11.1): toda llamada usa L según la fase aunque no pase
# L_s explícitamente (scripts de calibración y sensibilidad).
_L_S_DEFAULT = _CONSTANTS["L_s"]

# Minimum physically plausible surface temperature (°C).
# Used to clamp the iterative T_s solver.
T_COLD_MIN = -40.0

# Maximum iterations and convergence tolerance for the T_s solver.
_MAX_ITER = 50
_TOL_C    = 0.01   # °C


def CleanIceModel(timestep, Sdown, Ldown, T_a, u, q_a, r,
                  albedo_i, epsilon_i, z_0_i,
                  g, k_vk, sigma, Rgas, Mair, L_v, L_f,
                  rho_w, c_w, c_ad, rho_i,
                  T_f, p_a, z_a, L_s=None):
    """
    Energy-balance model for a bare-ice or snow surface (one timestep).

    Parameters
    ----------
    timestep          : float - time step (s)
    Sdown, Ldown      : float - incoming shortwave and longwave (W m-2)
    T_a               : float - air temperature (degC)
    u                 : float - wind speed (m s-1)
    q_a               : float - specific humidity of air (kg kg-1)
    r                 : float - rainfall rate (m s-1)
    albedo_i          : float - surface albedo (ice or snow)
    epsilon_i         : float - surface emissivity
    z_0_i             : float - aerodynamic roughness length (m)
    g, k_vk, sigma, Rgas, Mair, L_v, L_f, rho_w, c_w, c_ad, rho_i, T_f
                      : physical constants (config.CONSTANTS)
    p_a               : float - air pressure (Pa)
    z_a               : float - measurement height (m)
    L_s               : float - latent heat of sublimation (J kg-1); if None,
                        config.CONSTANTS["L_s"]

    Returns
    -------
    (melt, T_s, Snet, Ldown, Lup, H, LE, P, totflux)
      melt    : melt in the timestep (m w.e.); 0 below T_f
      T_s     : surface temperature (degC)
      Snet, Ldown, Lup, H, LE, P : flux components (W m-2, positive towards
                the surface)
      totflux : total flux at T_s (W m-2)
    """

    # ------------------------------------------------------------------
    # Shortwave — independent of T_s
    # ------------------------------------------------------------------
    Snet = Sdown * (1.0 - albedo_i)

    # Surface is assumed saturated (RH_sfc = 100 %)
    RH_sfc = 100.0

    def _eval_flux(T_s_try):
        """Return total flux and individual components for a given T_s."""
        Lup_   = Lup(T_s_try, epsilon_i, sigma)
        H_,  _ = H(T_a, T_s_try, u, q_a, z_a, z_0_i, g, c_ad, k_vk, Mair, Rgas, p_a)
        # Calor latente según la fase (D11.1): sublimación/deposición (L_s)
        # con la superficie bajo el punto de fusión; evaporación/condensación
        # (L_v) en fusión. Sin L_s se toma L_s de config.py.
        L_     = ((_L_S_DEFAULT if L_s is None else L_s)
                  if T_s_try < T_f else L_v)
        LE_    = Lat(T_a, T_s_try, u, q_a, RH_sfc, p_a, z_a, z_0_i, g, L_, k_vk, Mair, Rgas)
        P_     = P(T_a, T_s_try, r, rho_w, c_w)
        tot_   = Snet + Ldown + Lup_ + H_ + LE_ + P_
        return tot_, Lup_, H_, LE_, P_

    # --- Step 1: evaluate at melting point (same trigger as the original) ---
    totflux_melt, Lup_out, H_out, LE_out, P_out = _eval_flux(T_f)

    if totflux_melt >= 0.0:
        # ---- MELTING CONDITIONS ----
        T_s     = T_f
        totflux = totflux_melt
        # (B) m w.e. with rho_w
        melt = totflux * timestep / (rho_w * L_f)

    else:
        # ---- SUB-FREEZING CONDITIONS: bisection between T_COLD_MIN and T_f
        # F(Ts) decreases with Ts: F(T_lo = -40) > 0, F(T_hi = 0) < 0.
        # If F(mid) > 0 the root lies ABOVE mid → raise the floor (T_lo).
        # If no root exists above T_COLD_MIN (deep radiative deficit with
        # turbulence suppressed), T_hi walks down and T_s clamps at -40 °C
        # with a small negative residual — the intended clamp behaviour.
        T_lo = T_COLD_MIN
        T_hi = T_f

        for _ in range(_MAX_ITER):
            T_mid = 0.5 * (T_lo + T_hi)
            flux_mid, _, _, _, _ = _eval_flux(T_mid)
            if flux_mid > 0.0:
                T_lo = T_mid
            else:
                T_hi = T_mid
            if (T_hi - T_lo) < _TOL_C:
                break

        T_s = 0.5 * (T_lo + T_hi)

        # Re-evaluate fluxes at converged T_s
        totflux, Lup_out, H_out, LE_out, P_out = _eval_flux(T_s)

        # No melt when surface is sub-freezing
        melt = 0.0

    # ------------------------------------------------------------------
    # (D) extended return tuple
    # ------------------------------------------------------------------
    return melt, T_s, Snet, Ldown, Lup_out, H_out, LE_out, P_out, totflux
