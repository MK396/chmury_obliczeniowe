import numpy as np


def get_article_scenario() -> dict:
    """Zwraca dokładny scenariusz bazowy z artykułu Wei et al. (2010): 3 zadania, 5 zasobów."""
    return {
        "name": "Scenariusz bazowy z artykułu Wei et al. (2010)",
        "t_hat": np.array([
            [6.0, 5.0, 4.0, 3.5, 3.0],
            [5.0, 4.2, 3.6, 3.0, 2.8],
            [4.0, 3.5, 3.2, 2.8, 2.4],
        ], dtype=float),
        "p": np.array([1.0, 1.2, 1.5, 1.8, 2.0], dtype=float),
        "k": [2, 3, 4],
        "w_t": 0.5,
        "w_e": 0.5,
        "T_max": np.array([20.0, 20.0, 20.0], dtype=float),
        "M_max": np.array([30.0, 30.0, 30.0], dtype=float),
    }


def get_extended_scenario() -> dict:
    """Zwraca rozszerzony scenariusz z Etapu 3 (experiments.py): 5 zadań, 6 zasobów."""
    return {
        "name": "Scenariusz rozszerzony z Etapu 3 (5 zadań, 6 zasobów)",
        "t_hat": np.array([
            [8.0, 6.5, 5.2, 4.0, 3.2, 2.5],
            [7.5, 6.0, 4.8, 3.8, 3.0, 2.4],
            [6.5, 5.5, 4.5, 3.5, 2.8, 2.2],
            [9.0, 7.2, 5.8, 4.4, 3.5, 2.8],
            [7.0, 5.8, 4.6, 3.6, 2.9, 2.3],
        ], dtype=float),
        "p": np.array([1.0, 1.3, 1.6, 2.0, 2.4, 2.8], dtype=float),
        "k": [3, 3, 4, 2, 3],
        "w_t": 0.6,
        "w_e": 0.4,
        "T_max": np.array([15.0, 15.0, 15.0, 15.0, 15.0], dtype=float),
        "M_max": np.array([40.0, 40.0, 40.0, 40.0, 40.0], dtype=float),
    }


def generate_instance(
    n: int,
    m: int,
    load_factor: float = 1.5,
    price_ratio: float = 2.5,
    speed_ratio: float = 2.5,
    w_t: float = 0.5,
    seed: int = 42,
    allow_multiple_per_resource: bool = False,
) -> dict:
    """
    Generuje deterministyczną, poprawną instancję problemu alokacji zasobów w chmurze
    zgodną z założeniami z Etapu 2 i artykułu Wei et al. (2010):
      - p_1 < p_2 < ... < p_m
      - t_hat_{i,1} > t_hat_{i,2} > ... > t_hat_{i,m} dla każdego zadania S_i

    Parametry:
    - n: liczba zadań (graczy)
    - m: liczba zasobów obliczeniowych
    - load_factor (rho): docelowy średni współczynnik obciążenia zasobu = sum(k_i) / m
    - price_ratio: stosunek ceny najdroższego do najtańszego zasobu (p_m / p_1)
    - speed_ratio: stosunek czasu na najwolniejszym do najszybszego zasobu (t_hat_{i,1} / t_hat_{i,m})
    - w_t: waga czasu (w_e = 1 - w_t)
    - seed: ziarno generatora losowego dla 100% powtarzalności
    - allow_multiple_per_resource: jeśli False, wymusza 1 <= k_i <= m
    """
    rng = np.random.default_rng(seed)
    w_e = round(1.0 - w_t, 6)

    # 1. Ceny zasobów: ściśle rosnące p_1 < ... < p_m, zaczynając od 1.0
    if m == 1:
        p = np.array([1.0], dtype=float)
    else:
        raw_steps = rng.uniform(0.6, 1.4, size=m - 1)
        cum_steps = np.cumsum(raw_steps)
        cum_steps = cum_steps / cum_steps[-1]  # normalizacja do (0, 1]
        p = np.concatenate(([1.0], 1.0 + (price_ratio - 1.0) * cum_steps))
        p = np.round(p, 3)

    # 2. Czasy bazowe t_hat_{ij}: ściśle malejące względem j dla każdego i
    # Czas zależy od bazowego rozmiaru zadania S_i oraz mocy zasobu R_j (+ niewielki szum)
    t_hat = np.zeros((n, m), dtype=float)
    for i in range(n):
        base_fast = rng.uniform(2.0, 4.0)  # czas na najszybszym zasobie R_m
        base_slow = base_fast * speed_ratio * rng.uniform(0.9, 1.1)
        if m == 1:
            t_hat[i, 0] = round(base_fast, 3)
        else:
            raw_dec = rng.uniform(0.5, 1.5, size=m - 1)
            cum_dec = np.cumsum(raw_dec)
            cum_dec = cum_dec / cum_dec[-1]
            # Od najwolniejszego (j=0) do najszybszego (j=m-1)
            row = np.concatenate(([base_slow], base_slow - (base_slow - base_fast) * cum_dec))
            t_hat[i] = np.round(row, 3)

    # 3. Liczba podzadań k_i tak, aby sum(k_i) / m było możliwie bliskie load_factor
    target_total = max(n, int(round(load_factor * m)))
    if not allow_multiple_per_resource:
        target_total = min(target_total, n * m)

    k = np.ones(n, dtype=int)
    remaining = target_total - n
    max_ki = m if not allow_multiple_per_resource else max(m, target_total)

    while remaining > 0:
        candidates = [idx for idx in range(n) if k[idx] < max_ki]
        if not candidates:
            break
        chosen = int(rng.choice(candidates))
        k[chosen] += 1
        remaining -= 1

    return {
        "name": f"Instancja losowa (n={n}, m={m}, rho={np.sum(k)/m:.2f}, seed={seed})",
        "t_hat": t_hat,
        "p": p,
        "k": k.tolist(),
        "w_t": w_t,
        "w_e": w_e,
        "T_max": np.full(n, np.inf, dtype=float),
        "M_max": np.full(n, np.inf, dtype=float),
        "meta": {
            "n": n,
            "m": m,
            "target_load_factor": load_factor,
            "actual_load_factor": float(np.sum(k) / m),
            "price_ratio": price_ratio,
            "speed_ratio": speed_ratio,
            "seed": seed,
        },
    }


def compute_bip_ideal_reference(instance: dict) -> dict:
    """
    Oblicza idealne czasy T_task i wydatki E_task poszczególnych zadań w BIP
    (zakładając brak współdzielenia zasobów, N_j = 1) — naturalny punkt odniesienia
    użytkownika do wyznaczania limitów QoS w Eksperymencie 4.
    """
    from algorithms import independent_optimization
    t_hat, p, k = instance["t_hat"], instance["p"], instance["k"]
    a_bip = independent_optimization(t_hat, p, k, instance["w_t"], instance["w_e"])
    return {
        "a_bip": a_bip,
        "T_task": np.max(a_bip * t_hat, axis=1),
        "E_task": np.sum(a_bip * t_hat * p, axis=1),
    }


def apply_qos_limits(instance: dict, ref_eval: dict, alpha_t: float = np.inf, alpha_m: float = np.inf) -> dict:
    """
    Zwraca kopię instancji z nałożonymi limitami QoS jako wielokrotność
    referencyjnych czasów T_task i wydatków E_task (np. z compute_bip_ideal_reference):
      T_max[i] = alpha_t * ref_eval['T_task'][i]
      M_max[i] = alpha_m * ref_eval['E_task'][i]
    """
    inst = dict(instance)
    n = inst["t_hat"].shape[0]
    inst["T_max"] = (
        np.round(alpha_t * ref_eval["T_task"], 4) if np.isfinite(alpha_t) else np.full(n, np.inf, dtype=float)
    )
    inst["M_max"] = (
        np.round(alpha_m * ref_eval["E_task"], 4) if np.isfinite(alpha_m) else np.full(n, np.inf, dtype=float)
    )
    return inst
