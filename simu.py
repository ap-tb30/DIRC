import math
import numpy as np
import matplotlib.pyplot as plt


def bs_put_price(S0, K, T, r, sigma):
    #analytical formula for vanilla BS put
    if T == 0:
        return max(K - S0, 0.0)
    if sigma == 0:
        ST = S0 * math.exp(r * T)
        return math.exp(-r * T) * max(K - ST, 0.0)

    d1 = (math.log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    def N(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    put = K * math.exp(-r * T) * N(-d2) - S0 * N(-d1)
    return put

def price_down_and_in_put_mc_bb_cv(
    S0, K, B, T, r, sigma,
    n_paths, n_steps, seed=123
):
    import numpy as np
    import math

    if not (B < S0):
        put_bs = bs_put_price(S0, K, T, r, sigma)
        return {
            "price": put_bs,
            "error": 0.0,
        }

    if T <= 0:
        payoff = max(K - S0, 0.0) if S0 <= B else 0.0
        return {"price": payoff, "error": 0.0, "beta": 0.0}

    rng = np.random.default_rng(seed)
    dt = T / n_steps
    disc = math.exp(-r * T)

    mu = (r - 0.5 * sigma**2) * dt
    vol = sigma * math.sqrt(dt)
    logB = math.log(B)

    # Antithétique
    X = np.empty(2 * n_paths)
    Y = np.empty(2 * n_paths)

    idx = 0

    for p in range(n_paths):
        logS_p = math.log(S0)
        logS_m = logS_p

        hit_p = logS_p <= logB
        hit_m = logS_m <= logB

        for _ in range(n_steps):
            z = rng.standard_normal()
            z_a = -z

            # +Z
            logS_next_p = logS_p + mu + vol * z
            # -Z
            logS_next_m = logS_m + mu + vol * z_a

            # Brownian Bridge +Z
            if not hit_p:
                if logS_next_p <= logB:
                    hit_p = True
                else:
                    a = logS_p - logB
                    c = logS_next_p - logB
                    if a > 0 and c > 0 and sigma > 0:
                        p_hit = math.exp(-2 * a * c / (sigma**2 * dt))
                        if rng.random() < min(1.0, p_hit):
                            hit_p = True

            # Brownian Bridge -Z
            if not hit_m:
                if logS_next_m <= logB:
                    hit_m = True
                else:
                    a = logS_m - logB
                    c = logS_next_m - logB
                    if a > 0 and c > 0 and sigma > 0:
                        p_hit = math.exp(-2 * a * c / (sigma**2 * dt))
                        if rng.random() < min(1.0, p_hit):
                            hit_m = True

            logS_p = logS_next_p
            logS_m = logS_next_m

        ST_p = math.exp(logS_p)
        ST_m = math.exp(logS_m)

        vp = disc * max(K - ST_p, 0.0)
        vm = disc * max(K - ST_m, 0.0)

        X[idx] = vp if hit_p else 0.0
        Y[idx] = vp
        idx += 1

        X[idx] = vm if hit_m else 0.0
        Y[idx] = vm
        idx += 1

    # Control variate
    put_bs = bs_put_price(S0, K, T, r, sigma)

    Yc = Y - Y.mean()
    Xc = X - X.mean()
    varY = np.mean(Yc * Yc)

    beta = np.mean(Xc * Yc) / varY if varY > 0 else 0.0

    Z = X - beta * (Y - put_bs)

    price = float(np.mean(Z))
    error = float(np.std(Z, ddof=1) / math.sqrt(len(Z)))

    return {
        "price": price,
        "error": error,
    }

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

    di_put = output["price"]

    # PV de la partie obligataire (principal + coupon bullet)
    df = math.exp(-r * T)
    pv_bond_plus_coupon = notional * (1.0 + coupon_rate) * df

    # Note = bond+coupon - option (investisseur short DI put)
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
    s0_grid = np.linspace(s0_min, s0_max, n_points)
    deltas_classic = []
    h_relative=h
    for s0 in s0_grid:
        h = h_relative * s0

        price_up = DIRC(
            s0 + h, K, B, T, r, sigma, coupon,
            n_paths, n_steps, notional, seed
        )

        price_down = DIRC(
            s0 - h, K, B, T, r, sigma, coupon,
            n_paths, n_steps, notional, seed
        )

        delta_money = (price_up - price_down) / (2*h)   # € / €
        delta_classic = delta_money * K / notional      # ~0..1

        deltas_classic.append(delta_classic)

    plt.figure()
    plt.plot(s0_grid, deltas_classic)
    plt.xlabel("S₀")
    plt.ylabel("Delta équivalent action (Δ×K/Notional)")
    plt.title("Delta en fonction du spot initial")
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
    """
    Trace la courbe du Delta en fonction de S0 par différences finies centrées.
    """

    s0_grid = np.linspace(s0_min, s0_max, n_points)
    gammas = []
    h_relative=h

    for s0 in s0_grid:
        h = h_relative * s0

        price_up= DIRC(
            s0 + h, K, B, T, r, sigma, coupon,
            n_paths, n_steps, notional, seed
        )
        
        price_m = DIRC(
            s0, K, B, T, r, sigma, coupon,
            n_paths, n_steps, notional, seed
        )
        
        price_down = DIRC(
            s0 - h, K, B, T, r, sigma, coupon,
            n_paths, n_steps, notional, seed
        )

        gamma = (price_up - 2*price_m + price_down) / (h * h)
        gammas.append(gamma*K/notional)

    plt.figure()
    plt.plot(s0_grid, gammas)
    plt.xlabel("S₀")
    plt.ylabel("Gamma équivalent action (% notionnel / spot pt)")
    plt.title("Gamma en fonction du spot initial")
    plt.grid(True)
    plt.show()

    
def plot_convergence_n_paths(
    S0, K, B, T, r, sigma, coupon_rate,
    n_steps, notional,
    n_paths_list=None,
    seed=123,
    logy=False,
    show=True,
):
    if n_paths_list is None:
        n_paths_list = [10, 50, 100, 1_000, 5_000, 10_000, 50_000, 100_000]

    # Quantile normal pour 95%
    z = 1.96

    prices = []
    errors = []
    for n_paths in n_paths_list:
        price, err = DIRC(
            S0, K, B, T, r, sigma, coupon_rate,
            n_paths, n_steps, notional, seed,
            return_error=True
        )
        prices.append(price)
        errors.append(err)

    prices = np.array(prices, dtype=float)
    errors = np.array(errors, dtype=float)

    ci_low = prices - z * errors
    ci_high = prices + z * errors

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(n_paths_list, prices, marker="o", linestyle="-", label="Estimateur MC")
    plt.fill_between(n_paths_list, ci_low, ci_high, alpha=0.20,
                     label=f"IC {int(conf_level*100)}%")

    plt.xscale("log")
    if logy:
        plt.yscale("log")

    plt.xlabel("n_paths (échelle logarithmique)")
    plt.ylabel("Prix")
    plt.title("Convergence Monte Carlo : prix vs n_paths (avec ICA)")
    plt.grid(True, which="both", linestyle="--", linewidth=0.6)
    plt.legend()

    if show:
        plt.show()

    return np.array(n_paths_list), prices, errors, ci_low, ci_high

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
    plt.title("Vega en fonction du spot initial")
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

if __name__ == "__main__":


       

    plot_vomma_vs_s0(
        s0_min=70,
        s0_max=200,
        n_points=60,
        h=0.05,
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

    output = price_down_and_in_put_mc_bb_cv(
        S0=S0, K=K, B=B, T=T, r=r, sigma=sigma,
        n_paths=n_paths, n_steps=n_steps, seed=seed
    )
    di_put = output["price"]
    print(di_put)
    plot_convergence_n_paths(
        S0, K, B, T, r, sigma, coupon,
        n_steps, notional,
        n_paths_list=None,
        seed=123,
        logy=False,
        show=True
    )    
"""