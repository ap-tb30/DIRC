# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# Black–Scholes vanilla put
# -----------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_put_price(S0: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    if T <= 0:
        return max(K - S0, 0.0)
    if sigma <= 0:
        # Deterministic under forward drift
        fwd = S0 * math.exp((r - q) * T)
        disc = math.exp(-r * T)
        return disc * max(K - fwd, 0.0)

    vol_sqrt = sigma * math.sqrt(T)
    d1 = (math.log(S0 / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt
    d2 = d1 - vol_sqrt
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S0 * math.exp(-q * T) * _norm_cdf(-d1)


# -----------------------------
# Tridiagonal solver (Thomas)
# -----------------------------
def solve_tridiagonal(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    n = b.size
    cp = np.empty(n - 1, dtype=float)
    dp = np.empty(n, dtype=float)

    # Forward sweep
    beta = b[0]
    if abs(beta) < 1e-14:
        raise ValueError("Singular tridiagonal system (b[0] ~ 0).")

    cp[0] = c[0] / beta
    dp[0] = d[0] / beta

    for i in range(1, n - 1):
        beta = b[i] - a[i - 1] * cp[i - 1]
        if abs(beta) < 1e-14:
            raise ValueError(f"Singular tridiagonal system at i={i}.")
        cp[i] = c[i] / beta
        dp[i] = (d[i] - a[i - 1] * dp[i - 1]) / beta

    beta = b[n - 1] - a[n - 2] * cp[n - 2] if n > 1 else b[0]
    if abs(beta) < 1e-14:
        raise ValueError("Singular tridiagonal system (last row).")
    dp[n - 1] = (d[n - 1] - (a[n - 2] * dp[n - 2] if n > 1 else 0.0)) / beta

    # Back substitution
    x = np.empty(n, dtype=float)
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


# -----------------------------
# PDE pricer: Down-and-Out put via CN (+ optional Rannacher)
# -----------------------------
@dataclass
class GridSpec:
    M: int = 600          # number of space steps (S grid has M+1 nodes)
    N: int = 1200         # number of time steps
    Smax_mult: float = 6  # Smax = Smax_mult * K by default


def down_and_out_put_pde_cn(
    S0: float,
    K: float,
    B: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    grid: GridSpec = GridSpec(),
    Smax: Optional[float] = None,
    rannacher_steps: int = 2,  # number of initial half-steps with implicit Euler (Rannacher)
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Price a Down-and-Out put (continuous monitoring) by finite differences (Crank–Nicolson).
    Domain: S in [B, Smax], with boundary V(B,t)=0 and V(Smax,t)=0.

    Returns:
      price_DO_at_S0, S_grid, V_grid_at_t0 (full grid at t=0).
    """
    if not (B < S0):
        # Already knocked out at t=0 if S0<=B (continuous monitoring)
        return 0.0, np.array([B, S0]), np.array([0.0, 0.0])

    if T <= 0:
        return 0.0 if S0 <= B else max(K - S0, 0.0), np.array([B, S0]), np.array([0.0, 0.0])

    if Smax is None:
        Smax = max(grid.Smax_mult * K, 2.5 * S0, K + 4.0 * sigma * math.sqrt(T) * S0)
    Smax = max(Smax, S0 * 1.1, K * 1.1)

    M, N = int(grid.M), int(grid.N)
    if M < 5 or N < 5:
        raise ValueError("Choose a reasonable grid: M,N >= 5.")

    dS = (Smax - B) / M
    dt = T / N

    S = B + dS * np.arange(M + 1, dtype=float)  # includes boundaries
    # terminal payoff
    V = np.maximum(K - S, 0.0)
    # boundary conditions (DO)
    V[0] = 0.0
    V[-1] = 0.0

    # Precompute operator coefficients on interior nodes i=1..M-1
    Si = S[1:-1]
    a = 0.5 * sigma * sigma * Si * Si
    b = (r - q) * Si
    c0 = -r

    alpha = a / (dS * dS) - b / (2.0 * dS)     # multiplies V_{i-1}
    beta  = -2.0 * a / (dS * dS) + c0          # multiplies V_i
    gamma = a / (dS * dS) + b / (2.0 * dS)     # multiplies V_{i+1}

    # Matrix A for LV on interior:
    # (LV)_i = alpha_i V_{i-1} + beta_i V_i + gamma_i V_{i+1}
    # Time stepping schemes will build (I - theta*dt*A) etc.

    def step_theta(V_next: np.ndarray, theta: float, dt_local: float) -> np.ndarray:

        Vin_next = V_next[1:-1].copy()

        # Build rhs = (I + (1-theta)*dt*A) * V^{n+1}
        rhs = Vin_next.copy()
        if 1.0 - theta != 0.0:
            rhs += (1.0 - theta) * dt_local * (
                alpha * V_next[0:-2] + beta * V_next[1:-1] + gamma * V_next[2:]
            )

        n = M - 1
        diag = 1.0 - theta * dt_local * beta
        sub  = -theta * dt_local * alpha[1:]   # links i with i-1 (interior)
        sup  = -theta * dt_local * gamma[:-1]  # links i with i+1

        Vin = solve_tridiagonal(sub, diag, sup, rhs)

        V_out = V_next.copy()
        V_out[0] = 0.0
        V_out[-1] = 0.0
        V_out[1:-1] = Vin
        return V_out

    if rannacher_steps > 0:
        half_dt = dt / 2.0
        steps = min(rannacher_steps, 10)
        for _ in range(steps):
            V = step_theta(V, theta=1.0, dt_local=half_dt)
            V = step_theta(V, theta=1.0, dt_local=half_dt)
        n_done = steps
    else:
        n_done = 0

    # Remaining steps with Crank–Nicolson (theta=0.5)
    for _ in range(n_done, N):
        V = step_theta(V, theta=0.5, dt_local=dt)

    # Interpolate price at S0
    if S0 <= B:
        price = 0.0
    elif S0 >= Smax:
        price = 0.0
    else:
        j = int((S0 - B) / dS)
        j = min(max(j, 0), M - 1)
        S_lo, S_hi = S[j], S[j + 1]
        V_lo, V_hi = V[j], V[j + 1]
        w = (S0 - S_lo) / (S_hi - S_lo)
        price = (1.0 - w) * V_lo + w * V_hi

    return float(price), S, V


def down_and_in_put_pde(
    S0: float,
    K: float,
    B: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    grid: GridSpec = GridSpec(),
    Smax: Optional[float] = None,
    rannacher_steps: int = 2,
) -> float:
    vanilla = bs_put_price(S0, K, T, r, q, sigma)
    do_price, _, _ = down_and_out_put_pde_cn(
        S0, K, B, T, r, 0, sigma, grid=grid, Smax=Smax, rannacher_steps=rannacher_steps
    )
    di_price = vanilla - do_price
    # numeric guard
    return float(max(di_price, 0.0))

def price_down_and_in_put_mc_bb_cv(
    S0, K, B, T, r, sigma,
    n_paths=1, n_steps=1, seed=123
):
    grid=GridSpec(M=250, N=500, Smax_mult=6)
    di_price = down_and_in_put_pde(
        S0, K, B, T, r, q, sigma, grid=grid, rannacher_steps=2
    )
    return di_price


def DIRC(
    S0, K, B, T, r, sigma,
    coupon_rate,
    n_paths, n_steps,
    notional,
    seed,
    return_error=False,   # <-- NEW
):
    output = price_down_and_in_put_mc_bb_cv(
        S0=S0, K=K, B=B, T=T, r=r, sigma=sigma,
        n_paths=n_paths, n_steps=n_steps, seed=seed
    )

    di_put = output

    df = math.exp(-r * T)
    pv_bond_plus_coupon = notional * (1.0 + coupon_rate) * df

    price_note = pv_bond_plus_coupon - (notional / K) * di_put

    if not return_error:
        return price_note
    error_note = (notional / K) * output.get("error", 0.0)

    return price_note, error_note

def plot_delta_vs_s0(
    s0_min,
    s0_max,
    n_points,
    h,
    K,
    B,
    T,
    r,
    sigma,
    coupon,
    n_paths,
    n_steps,
    notional,
    seed=123
):
    h_relative=h
    s0_grid = np.linspace(s0_min, s0_max, n_points)
    deltas_classic = []

    for s0 in s0_grid:
        h = h_relative * s0

        prix_up = DIRC(
            s0 + h, K, B, T, r, sigma, coupon,
            n_paths, n_steps, notional, seed
        )

        prix_down = DIRC(
            s0 - h, K, B, T, r, sigma, coupon,
            n_paths, n_steps, notional, seed
        )

        delta_money = (prix_up - prix_down) / (2*h)   # € / €
        delta_classic = delta_money * K / notional      # ~0..1

        deltas_classic.append(delta_classic)

    plt.figure()
    plt.plot(s0_grid, deltas_classic)
    plt.xlabel("S₀")
    plt.ylabel("Delta équivalent action (Δ×K/Notional)")
    plt.title("Delta classique en fonction du spot initial")
    plt.grid(True)
    plt.show()

def plot_gamma_vs_s0(
    s0_min,
    s0_max,
    n_points,
    h,
    K,
    B,
    T,
    r,
    sigma,
    coupon,
    n_paths,
    n_steps,
    notional,
    seed=123
):
    h_relative=h
    s0_grid = np.linspace(s0_min, s0_max, n_points)
    gammas = []

    for s0 in s0_grid:
        h = h_relative * s0

        prix_up= DIRC(
            s0 + h, K, B, T, r, sigma, coupon,
            n_paths, n_steps, notional, seed
        )
        
        prix_m = DIRC(
            s0, K, B, T, r, sigma, coupon,
            n_paths, n_steps, notional, seed
        )
        
        prix_down = DIRC(
            s0 - h, K, B, T, r, sigma, coupon,
            n_paths, n_steps, notional, seed
        )

        gamma = (prix_up - 2*prix_m + prix_down) / (h * h)
        gammas.append(gamma*K/notional)

    plt.figure()
    plt.plot(s0_grid, gammas)
    plt.xlabel("S₀")
    plt.ylabel("Gamma")
    plt.title("Gamma en fonction du spot initial")
    plt.grid(True)
    plt.show()
    
def plot_vega_vs_s0(
    s0_min,
    s0_max,
    n_points,
    h,# diff absolue surla vol
    K,
    B,
    T,
    r,
    sigma,
    coupon,
    n_paths,
    n_steps,
    notional,
    seed=123,
    s0=100
):

    s0_grid = np.linspace(s0_min, s0_max, n_points)
    vegas = []

    for s0 in s0_grid:

        vol_up = DIRC(
            s0, K, B, T, r, sigma+h, coupon,
            n_paths, n_steps, notional, seed
        )

        vol_down = DIRC(
            s0, K, B, T, r, sigma-h, coupon,
            n_paths, n_steps, notional, seed
        )

        vega = (vol_up - vol_down) / (2*h)   # € / €

        vegas.append(vega* K / notional)

    plt.figure()
    plt.plot(s0_grid, vegas)
    plt.xlabel("S₀")
    plt.ylabel("Vega (% notionnel / vol pt)")
    plt.title("Vega classique en fonction du spot initial")
    plt.grid(True)
    plt.show()
    
def plot_vomma_vs_s0(
    s0_min,
    s0_max,
    n_points,
    h,          # diff absolue surla vol
    K,
    B,
    T,
    r,
    sigma,
    coupon,
    n_paths,
    n_steps,
    notional,
    seed=123
):

    s0_grid = np.linspace(s0_min, s0_max, n_points)
    vommas = []

    for s0 in s0_grid:

        vol_up = DIRC(
            s0, K, B, T, r, sigma + h, coupon,
            n_paths, n_steps, notional, seed
        )

        vol_m = DIRC(
            s0, K, B, T, r, sigma, coupon,
            n_paths, n_steps, notional, seed
        )

        vol_down = DIRC(
            s0, K, B, T, r, sigma - h, coupon,
            n_paths, n_steps, notional, seed
        )

        vomma = (vol_up - 2.0 * vol_m + vol_down) / (h * h)
        vommas.append(vomma*K/notional)

    plt.figure()
    plt.plot(s0_grid, vommas)
    plt.xlabel("S₀")
    plt.ylabel("Vomma (% notionnel / vol pt)")
    plt.title("Vomma en fonction du spot initial")
    plt.grid(True)
    plt.show()
    
# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    S0 = 100.0
    K = 100.0
    B = 70.0
    T = 1.0
    r = 0.02
    q = 0.00
    sigma = 0.25

    grid = GridSpec(M=700, N=1400, Smax_mult=6)

    plot_vomma_vs_s0(
        s0_min=70,
        s0_max=200,
        n_points=30,
        h=0.01,
        K=100,
        B=70,
        T=1.0,
        r=0.02,
        sigma=0.25,
        coupon=0.08,
        n_paths=1_000,
        n_steps=150,
        notional=100,
        seed=123)


"""
    plot_gamma_vs_s0(
        s0_min=70,
        s0_max=120,
        n_points=30,
        h_relative=0.01,
        K=100,
        B=70,
        T=1.0,
        r=0.02,
        sigma=0.25,
        coupon=0.08,
        n_paths=10_000,
        n_steps=150,
        notional=1000,
        seed=123)
"""
"""

    do_price, S_grid, V0_grid = down_and_out_put_pde_cn(
        S0, K, B, T, r, q, sigma, grid=grid, rannacher_steps=2
    )
    di_price = down_and_in_put_pde(
        S0, K, B, T, r, q, sigma, grid=grid, rannacher_steps=2
    )
    vanilla = bs_put_price(S0, K, T, r, q, sigma)

    print(f"Vanilla put (BS):      {vanilla:.6f}")
    print(f"Down-and-Out put (PDE): {do_price:.6f}")
    print(f"Down-and-In put (PDE):  {di_price:.6f}")
    print(f"Check DI = Vanilla-DO:  {(vanilla-do_price):.6f}")
    
"""