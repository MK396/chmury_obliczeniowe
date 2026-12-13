import time
from itertools import combinations, product
import numpy as np

from model import evaluate, check_qos
from algorithms import independent_optimization, evol_optimize, verify_nash_equilibrium
from global_solver import solve_global_optimum, compute_price_of_anarchy
from instance_generator import get_article_scenario, get_extended_scenario, generate_instance


def brute_force_verify_binary(t_hat: np.ndarray, p: np.ndarray, k: list, w_t: float, w_e: float, T_max: np.ndarray, M_max: np.ndarray):
    """
    Pełny przegląd wszystkich kombinacji (tylko dla małych instancji)
    w celu 100% weryfikacji poprawności modelu MILP/MIQCP.
    """
    n, m = t_hat.shape
    strategies_per_task = []
    for i in range(n):
        task_strats = []
        for chosen in combinations(range(m), k[i]):
            vec = np.zeros(m, dtype=int)
            vec[list(chosen)] = 1
            task_strats.append(vec)
        strategies_per_task.append(task_strats)

    best_u = -np.inf
    best_a_u = None
    best_c = np.inf
    best_a_c = None

    for combo in product(*strategies_per_task):
        a = np.vstack(combo)
        ev = evaluate(a, t_hat, p, w_t, w_e)
        qos_ok, _, _ = check_qos(ev, T_max, M_max)
        if not qos_ok:
            continue
        sum_u = float(np.sum(ev["u_task"]))
        sum_c = float(np.sum(ev["C_task"]))
        if sum_u > best_u:
            best_u = sum_u
            best_a_u = a.copy()
        if sum_c < best_c:
            best_c = sum_c
            best_a_c = a.copy()

    return best_u, best_a_u, best_c, best_a_c


def validate_scenario(sc: dict, run_brute_force: bool = False):
    print("=" * 80)
    print(f"WALIDACJA: {sc['name']}")
    print("=" * 80)

    t_hat, p, k = sc["t_hat"], sc["p"], sc["k"]
    w_t, w_e = sc["w_t"], sc["w_e"]
    T_max, M_max = sc["T_max"], sc["M_max"]

    # 1. Etap 3: BIP + algorytm ewolucyjny (Nash)
    t0 = time.perf_counter()
    a_init = independent_optimization(t_hat, p, k, w_t, w_e, T_max, M_max)
    a_nash, history = evol_optimize(a_init, t_hat, p, w_t, w_e)
    t_evol = time.perf_counter() - t0

    res_init = evaluate(a_init, t_hat, p, w_t, w_e)
    res_nash = evaluate(a_nash, t_hat, p, w_t, w_e)
    is_ne, _ = verify_nash_equilibrium(a_nash, k, t_hat, p, w_t, w_e)
    qos_nash, _, _ = check_qos(res_nash, T_max, M_max)

    print(f"[Etap 3 - BIP]        sum(u) = {np.sum(res_init['u_task']):.6f} | sum(C) = {np.sum(res_init['C_task']):.4f}")
    print(f"[Etap 3 - Nash/Ewol.] sum(u) = {np.sum(res_nash['u_task']):.6f} | sum(C) = {np.sum(res_nash['C_task']):.4f} | "
          f"kroki={len(history)-1} | NE={is_ne} | QoS={qos_nash} | czas={t_evol*1000:.2f} ms")

    # 2. Etap 4: Gurobi MIQCP (max sum u_i, a_ij in {0,1})
    opt_u = solve_global_optimum(
        t_hat, p, k, w_t, w_e, T_max, M_max,
        objective="utility", allow_multiple_per_resource=False, solver="gurobi"
    )
    print(f"[Gurobi max sum(u)]   sum(u) = {opt_u['objective_value']:.6f} | sum(C) = {np.sum(opt_u['eval']['C_task']):.4f} | "
          f"status={opt_u['status']} | QoS={opt_u['qos_ok']} | czas={opt_u['solve_time']*1000:.2f} ms")

    # 3. Etap 4: Gurobi MILP (min sum C_i, a_ij in {0,1})
    opt_c_g = solve_global_optimum(
        t_hat, p, k, w_t, w_e, T_max, M_max,
        objective="cost", allow_multiple_per_resource=False, solver="gurobi"
    )
    print(f"[Gurobi min sum(C)]   sum(u) = {np.sum(opt_c_g['eval']['u_task']):.6f} | sum(C) = {opt_c_g['objective_value']:.4f} | "
          f"status={opt_c_g['status']} | QoS={opt_c_g['qos_ok']} | czas={opt_c_g['solve_time']*1000:.2f} ms")

    # 4. Etap 4: SciPy HiGHS MILP (min sum C_i, a_ij in {0,1}) - weryfikacja spójności solverów
    opt_c_h = solve_global_optimum(
        t_hat, p, k, w_t, w_e, T_max, M_max,
        objective="cost", allow_multiple_per_resource=False, solver="highs", time_limit=10.0
    )
    print(f"[HiGHS  min sum(C)]   sum(u) = {np.sum(opt_c_h['eval']['u_task']):.6f} | sum(C) = {opt_c_h['objective_value']:.4f} | "
          f"status={opt_c_h['status']} | QoS={opt_c_h['qos_ok']} | czas={opt_c_h['solve_time']*1000:.2f} ms")

    if opt_c_h["status"] == "OPTIMAL":
        assert abs(opt_c_g["objective_value"] - opt_c_h["objective_value"]) < 1e-5, \
            "Rozbieżność między Gurobi a HiGHS dla kryterium kosztowego!"

    # 5. Porównanie trybu a_ij in N_0 (allow_multiple_per_resource=True)
    opt_u_multi = solve_global_optimum(
        t_hat, p, k, w_t, w_e, T_max, M_max,
        objective="utility", allow_multiple_per_resource=True, solver="gurobi", time_limit=10.0
    )
    print(f"[Gurobi a_ij in N_0]  sum(u) = {opt_u_multi['objective_value']:.6f} | sum(C) = {np.sum(opt_u_multi['eval']['C_task']):.4f} | "
          f"status={opt_u_multi['status']} | max(a_ij)={np.max(opt_u_multi['a'])} | czas={opt_u_multi['solve_time']*1000:.2f} ms")

    # 6. Cena Anarchii (PoA)
    poa = compute_price_of_anarchy(res_nash, opt_u["eval"])
    print(f"\n[CENA ANARCHII (PoA)] PoA_u = {poa['poa_utility']:.5f} (strata użyteczności: {poa['efficiency_gap_pct']:.2f}%)")
    print("Macierz optymalna a* (Gurobi max sum u_i, a_ij in {0,1}):")
    print(opt_u["a"])
    print("Obciążenie zasobów N_j*:", opt_u["eval"]["N"])

    # 7. Opcjonalny pełny przegląd (brute-force) dla małych instancji
    if run_brute_force:
        bf_u, _, bf_c, _ = brute_force_verify_binary(t_hat, p, k, w_t, w_e, T_max, M_max)
        print(f"\n[BRUTE-FORCE CHECK]   max sum(u) = {bf_u:.6f} | min sum(C) = {bf_c:.4f}")
        assert abs(bf_u - opt_u["objective_value"]) < 1e-6, "Gurobi utility != brute-force!"
        assert abs(bf_c - opt_c_g["objective_value"]) < 1e-6, "Gurobi cost != brute-force!"
        print("  -> ZGODNOŚĆ 100% z pełnym przeglądem przestrzeni rozwiązań!")


def validate_qos_edge_case():
    print("=" * 80)
    print("WALIDACJA PRZYPADKU BRZEGOWEGO QoS (Scenariusz 3 z Etapu 3)")
    print("=" * 80)
    sc = get_article_scenario()
    T_max_tight = np.array([7.5, 8.0, 7.5])
    M_max = sc["M_max"]

    a_init = independent_optimization(sc["t_hat"], sc["p"], sc["k"], sc["w_t"], sc["w_e"], T_max_tight, M_max)
    res_init = evaluate(a_init, sc["t_hat"], sc["p"], sc["w_t"], sc["w_e"])
    qos_bip, _, _ = check_qos(res_init, T_max_tight, M_max)
    print(f"[Etap 3 - BIP]  QoS={qos_bip} | T_task={np.round(res_init['T_task'], 2)} vs T_max={T_max_tight}")

    a_nash, _ = evol_optimize(a_init, sc["t_hat"], sc["p"], sc["w_t"], sc["w_e"])
    res_nash = evaluate(a_nash, sc["t_hat"], sc["p"], sc["w_t"], sc["w_e"])
    qos_nash, t_ok, m_ok = check_qos(res_nash, T_max_tight, M_max)
    print(f"[Etap 3 - Nash] QoS={qos_nash} (T_ok={t_ok}, M_ok={m_ok}) | T_task={np.round(res_nash['T_task'], 2)} vs T_max={T_max_tight}")

    opt_u = solve_global_optimum(
        sc["t_hat"], sc["p"], sc["k"], sc["w_t"], sc["w_e"], T_max_tight, M_max,
        objective="utility", allow_multiple_per_resource=False, solver="gurobi"
    )
    bf_u, _, _, _ = brute_force_verify_binary(sc["t_hat"], sc["p"], sc["k"], sc["w_t"], sc["w_e"], T_max_tight, M_max)
    assert (opt_u["a"] is None) == (not np.isfinite(bf_u)), "Niezgodność z pełnym przeglądem dla przypadku QoS!"
    print(f"[Gurobi a_ij in {{0,1}}] Brak rozwiązania dopuszczalnego (status={opt_u['status']}, potwierdzone pełnym przeglądem)")

    opt_u_n0 = solve_global_optimum(
        sc["t_hat"], sc["p"], sc["k"], sc["w_t"], sc["w_e"], T_max_tight, M_max,
        objective="utility", allow_multiple_per_resource=True, solver="gurobi"
    )
    if opt_u_n0["a"] is not None:
        print(f"[Gurobi a_ij in N_0]   ZNALEZIONO ROZWIĄZANIE! status={opt_u_n0['status']} | "
              f"sum(u)={opt_u_n0['objective_value']:.6f} | T_task={np.round(opt_u_n0['eval']['T_task'], 2)} <= {T_max_tight}")


if __name__ == "__main__":
    # Scenariusz 1: Artykuł Wei et al. (2010) + pełna weryfikacja brute-force
    validate_scenario(get_article_scenario(), run_brute_force=True)

    # Scenariusz 2: Rozszerzona sieć z Etapu 3 (5 zadań, 6 zasobów)
    validate_scenario(get_extended_scenario(), run_brute_force=False)

    # Scenariusz 3: Przypadek brzegowy QoS z Etapu 3
    validate_qos_edge_case()

    # Scenariusz 4: Test generatora losowego (n=6, m=8, rho=1.75)
    inst_rand = generate_instance(n=6, m=8, load_factor=1.75, price_ratio=3.0, speed_ratio=3.0, w_t=0.5, seed=123)
    validate_scenario(inst_rand, run_brute_force=False)
