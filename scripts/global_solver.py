import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

from model import evaluate, check_qos

try:
    import gurobipy as gp
    from gurobipy import GRB
    HAS_GUROBI = True
except ImportError:
    HAS_GUROBI = False


def _compute_cost_bounds(
    t_hat: np.ndarray,
    p: np.ndarray,
    k: list,
    w_t: float,
    w_e: float,
    allow_multiple_per_resource: bool,
    T_max: np.ndarray,
    M_max: np.ndarray,
):
    """Wyznacza ciasne, matematycznie poprawne dolne i górne ograniczenia na C_i."""
    n, m = t_hat.shape
    k_tot = int(np.sum(k))
    max_load = k_tot if allow_multiple_per_resource else n

    c_lb = np.zeros(n, dtype=float)
    c_ub = np.zeros(n, dtype=float)

    for i in range(n):
        unit_exp = t_hat[i] * p
        if allow_multiple_per_resource:
            t_min = float(np.min(t_hat[i]))
            e_min = float(k[i] * np.min(unit_exp))
            e_max = float(k[i] * np.max(unit_exp))
        else:
            sorted_t = np.sort(t_hat[i])
            sorted_e = np.sort(unit_exp)
            t_min = float(sorted_t[k[i] - 1])
            e_min = float(np.sum(sorted_e[: k[i]]))
            e_max = float(np.sum(sorted_e[m - k[i] :]))

        t_max_possible = float(np.max(t_hat[i]) * max_load)
        if np.isfinite(T_max[i]):
            t_max_possible = min(t_max_possible, float(T_max[i]))
        if np.isfinite(M_max[i]):
            e_max = min(e_max, float(M_max[i]))

        c_lb[i] = max(1e-6, w_t * t_min + w_e * e_min)
        c_ub[i] = max(c_lb[i] + 1e-6, w_t * t_max_possible + w_e * e_max)

    return c_lb, c_ub


def _solve_gurobi(
    t_hat: np.ndarray,
    p: np.ndarray,
    k: list,
    w_t: float,
    w_e: float,
    T_max: np.ndarray,
    M_max: np.ndarray,
    objective: str,
    allow_multiple_per_resource: bool,
    time_limit: float,
    mip_gap: float,
    verbose: bool,
) -> dict:
    if not HAS_GUROBI:
        raise ImportError("Pakiet 'gurobipy' nie jest zainstalowany. Zainstaluj go przez: pip install gurobipy")

    n, m = t_hat.shape
    k_tot = int(np.sum(k))

    if not allow_multiple_per_resource and any(ki > m for ki in k):
        return {
            "status": "INFEASIBLE",
            "a": None,
            "eval": None,
            "objective_value": None,
            "mip_gap": None,
            "solve_time": 0.0,
            "solver": "gurobi",
            "objective": objective,
        }

    t0 = time.perf_counter()

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 1 if verbose else 0)
    env.start()

    model = gp.Model("cloud_global_allocation", env=env)
    model.Params.TimeLimit = time_limit
    model.Params.MIPGap = mip_gap
    if objective == "utility":
        model.Params.NonConvex = 2

    # Zmienne decyzyjne a_ij (liczba podzadań S_i na zasobie R_j)
    if allow_multiple_per_resource:
        a = model.addVars(n, m, vtype=GRB.INTEGER, lb=0, name="a")
        z = model.addVars(n, m, vtype=GRB.BINARY, name="z")
        for i in range(n):
            for j in range(m):
                a[i, j].UB = int(k[i])
                model.addConstr(z[i, j] <= a[i, j], name=f"link_lb_{i}_{j}")
                model.addConstr(a[i, j] <= int(k[i]) * z[i, j], name=f"link_ub_{i}_{j}")
    else:
        a = model.addVars(n, m, vtype=GRB.BINARY, name="a")
        z = a  # dla a_ij in {0, 1} wskaźnik aktywności z_ij == a_ij

    # Obciążenie zasobów N_j
    max_load = k_tot if allow_multiple_per_resource else n
    N = model.addVars(m, vtype=GRB.CONTINUOUS, lb=0.0, ub=float(max_load), name="N")
    for j in range(m):
        model.addConstr(N[j] == gp.quicksum(a[i, j] for i in range(n)), name=f"load_{j}")

    # Pełny przydział podzadań: sum_j a_ij == k_i
    for i in range(n):
        model.addConstr(gp.quicksum(a[i, j] for j in range(m)) == int(k[i]), name=f"assign_{i}")

    # Zmienne pomocnicze czasu T_i, wydatku E_i oraz kosztu C_i
    c_lb, c_ub = _compute_cost_bounds(t_hat, p, k, w_t, w_e, allow_multiple_per_resource, T_max, M_max)

    T = model.addVars(n, vtype=GRB.CONTINUOUS, lb=0.0, name="T")
    E = model.addVars(n, vtype=GRB.CONTINUOUS, lb=0.0, name="E")
    C = model.addVars(n, vtype=GRB.CONTINUOUS, lb=c_lb.tolist(), ub=c_ub.tolist(), name="C")

    for i in range(n):
        if np.isfinite(T_max[i]):
            T[i].UB = float(T_max[i])
        if np.isfinite(M_max[i]):
            E[i].UB = float(M_max[i])

        # Linearyzacja Big-M: T_i >= t_hat_ij * N_j dla z_ij == 1
        max_other_load = (k_tot - int(k[i])) if allow_multiple_per_resource else (n - 1)
        for j in range(m):
            big_m = float(t_hat[i, j]) * max(1, max_other_load)
            model.addConstr(
                T[i] >= float(t_hat[i, j]) * N[j] - big_m * (1.0 - z[i, j]),
                name=f"time_{i}_{j}",
            )

        # Wydatek i koszt zadania S_i
        model.addConstr(
            E[i] == gp.quicksum(float(p[j] * t_hat[i, j]) * a[i, j] for j in range(m)),
            name=f"expense_{i}",
        )
        model.addConstr(C[i] == w_t * T[i] + w_e * E[i], name=f"cost_{i}")

    # Funkcja celu
    if objective == "cost":
        model.setObjective(gp.quicksum(C[i] for i in range(n)), GRB.MINIMIZE)
    elif objective == "utility":
        u_lb = (1.0 / c_ub).tolist()
        u_ub = (1.0 / c_lb).tolist()
        u = model.addVars(n, vtype=GRB.CONTINUOUS, lb=u_lb, ub=u_ub, name="u")
        for i in range(n):
            model.addQConstr(u[i] * C[i] <= 1.0, name=f"util_{i}")
        model.setObjective(gp.quicksum(u[i] for i in range(n)), GRB.MAXIMIZE)
    else:
        raise ValueError(f"Nieznane kryterium '{objective}'. Użyj 'utility' lub 'cost'.")

    model.optimize()
    elapsed = time.perf_counter() - t0

    status_map = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INFEASIBLE",
        GRB.UNBOUNDED: "UNBOUNDED",
    }
    status_str = status_map.get(model.Status, f"STATUS_{model.Status}")

    if model.SolCount == 0:
        model.dispose()
        env.dispose()
        return {
            "status": status_str,
            "a": None,
            "eval": None,
            "objective_value": None,
            "mip_gap": None,
            "solve_time": elapsed,
            "solver": "gurobi",
            "objective": objective,
        }

    a_opt = np.zeros((n, m), dtype=int)
    for i in range(n):
        for j in range(m):
            a_opt[i, j] = int(round(a[i, j].X))

    mip_gap_val = float(model.MIPGap) if model.IsMIP else 0.0
    model.dispose()
    env.dispose()

    eval_res = evaluate(a_opt, t_hat, p, w_t, w_e)
    obj_val = float(np.sum(eval_res["u_task"])) if objective == "utility" else float(np.sum(eval_res["C_task"]))
    qos_ok, t_ok, m_ok = check_qos(eval_res, T_max, M_max)

    return {
        "status": status_str,
        "a": a_opt,
        "eval": eval_res,
        "objective_value": obj_val,
        "mip_gap": mip_gap_val,
        "solve_time": elapsed,
        "qos_ok": qos_ok,
        "t_ok": t_ok,
        "m_ok": m_ok,
        "solver": "gurobi",
        "objective": objective,
    }


def _solve_highs(
    t_hat: np.ndarray,
    p: np.ndarray,
    k: list,
    w_t: float,
    w_e: float,
    T_max: np.ndarray,
    M_max: np.ndarray,
    objective: str,
    allow_multiple_per_resource: bool,
    time_limit: float,
    mip_gap: float,
) -> dict:
    """
    Zapasowy solver MILP (100% open-source, bez limitów rozmiaru) oparty na SciPy HiGHS.
    Obsługuje dokładnie kryterium kosztowe: min sum_i C_i(a).
    """
    if objective != "cost":
        raise NotImplementedError(
            "Solver 'highs' obsługuje liniowe kryterium 'cost' (min sum C_i). "
            "Dla nieliniowego kryterium 'utility' (max sum u_i) użyj solver='gurobi'."
        )

    n, m = t_hat.shape
    k_tot = int(np.sum(k))

    if not allow_multiple_per_resource and any(ki > m for ki in k):
        return {
            "status": "INFEASIBLE",
            "a": None,
            "eval": None,
            "objective_value": None,
            "mip_gap": None,
            "solve_time": 0.0,
            "solver": "highs",
            "objective": objective,
        }

    t0 = time.perf_counter()

    # Układ wektora zmiennych x:
    # - a: n*m (indeksy 0 .. nm-1)
    # - z: n*m tylko jeśli allow_multiple_per_resource (indeksy nm .. 2nm-1)
    # - T: n (kolejne n indeksów)
    nm = n * m
    has_z = allow_multiple_per_resource
    idx_z_start = nm
    idx_T_start = 2 * nm if has_z else nm
    num_vars = idx_T_start + n

    # Funkcja celu: min sum_i (w_t * T_i + w_e * sum_j p_j * t_hat_ij * a_ij)
    c = np.zeros(num_vars, dtype=float)
    for i in range(n):
        c[idx_T_start + i] = w_t
        for j in range(m):
            c[i * m + j] = w_e * float(p[j] * t_hat[i, j])

    integrality = np.zeros(num_vars, dtype=int)
    lb = np.zeros(num_vars, dtype=float)
    ub = np.full(num_vars, np.inf, dtype=float)

    for i in range(n):
        for j in range(m):
            integrality[i * m + j] = 1
            ub[i * m + j] = float(k[i]) if allow_multiple_per_resource else 1.0
            if has_z:
                integrality[idx_z_start + i * m + j] = 1
                ub[idx_z_start + i * m + j] = 1.0
        if np.isfinite(T_max[i]):
            ub[idx_T_start + i] = float(T_max[i])

    rows, cols, vals = [], [], []
    con_lb, con_ub = [], []
    row_idx = 0

    # 1. Pełny przydział: sum_j a_ij == k_i
    for i in range(n):
        for j in range(m):
            rows.append(row_idx)
            cols.append(i * m + j)
            vals.append(1.0)
        con_lb.append(float(k[i]))
        con_ub.append(float(k[i]))
        row_idx += 1

    # 2. Powiązanie z_ij <= a_ij <= k_i * z_ij (gdy allow_multiple)
    if has_z:
        for i in range(n):
            for j in range(m):
                # z_ij - a_ij <= 0
                rows.extend([row_idx, row_idx])
                cols.extend([idx_z_start + i * m + j, i * m + j])
                vals.extend([1.0, -1.0])
                con_lb.append(-np.inf)
                con_ub.append(0.0)
                row_idx += 1

                # a_ij - k_i * z_ij <= 0
                rows.extend([row_idx, row_idx])
                cols.extend([i * m + j, idx_z_start + i * m + j])
                vals.extend([1.0, -float(k[i])])
                con_lb.append(-np.inf)
                con_ub.append(0.0)
                row_idx += 1

    # 3. Linearyzacja Big-M: T_i - t_hat_ij * sum_l a_lj - M_ij * z_ij >= -M_ij
    for i in range(n):
        max_other_load = (k_tot - int(k[i])) if allow_multiple_per_resource else (n - 1)
        for j in range(m):
            big_m = float(t_hat[i, j]) * max(1, max_other_load)
            z_col = (idx_z_start + i * m + j) if has_z else (i * m + j)

            rows.append(row_idx)
            cols.append(idx_T_start + i)
            vals.append(1.0)

            for l in range(n):
                coeff = -float(t_hat[i, j])
                if not has_z and l == i:
                    coeff -= big_m
                rows.append(row_idx)
                cols.append(l * m + j)
                vals.append(coeff)

            if has_z:
                rows.append(row_idx)
                cols.append(z_col)
                vals.append(-big_m)

            con_lb.append(-big_m)
            con_ub.append(np.inf)
            row_idx += 1

    # 4. Ograniczenie budżetu QoS: sum_j p_j * t_hat_ij * a_ij <= M_max[i]
    for i in range(n):
        if np.isfinite(M_max[i]):
            for j in range(m):
                rows.append(row_idx)
                cols.append(i * m + j)
                vals.append(float(p[j] * t_hat[i, j]))
            con_lb.append(-np.inf)
            con_ub.append(float(M_max[i]))
            row_idx += 1

    A_mat = csc_matrix((vals, (rows, cols)), shape=(row_idx, num_vars))
    constraints = LinearConstraint(A_mat, con_lb, con_ub)
    bounds = Bounds(lb, ub)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": time_limit, "mip_rel_gap": mip_gap},
    )
    elapsed = time.perf_counter() - t0

    if res.x is None:
        status_str = "INFEASIBLE" if res.status == 2 else f"STATUS_{res.status}"
        return {
            "status": status_str,
            "a": None,
            "eval": None,
            "objective_value": None,
            "mip_gap": None,
            "solve_time": elapsed,
            "solver": "highs",
            "objective": objective,
        }

    status_str = "OPTIMAL" if res.status == 0 else ("TIME_LIMIT" if res.status == 1 else f"STATUS_{res.status}")
    a_opt = np.rint(res.x[:nm]).astype(int).reshape((n, m))
    eval_res = evaluate(a_opt, t_hat, p, w_t, w_e)
    qos_ok, t_ok, m_ok = check_qos(eval_res, T_max, M_max)

    return {
        "status": status_str,
        "a": a_opt,
        "eval": eval_res,
        "objective_value": float(np.sum(eval_res["C_task"])),
        "mip_gap": 0.0 if res.status == 0 else None,
        "solve_time": elapsed,
        "qos_ok": qos_ok,
        "t_ok": t_ok,
        "m_ok": m_ok,
        "solver": "highs",
        "objective": objective,
    }


def solve_global_optimum(
    t_hat: np.ndarray,
    p: np.ndarray,
    k: list,
    w_t: float = 0.5,
    w_e: float = 0.5,
    T_max: np.ndarray = None,
    M_max: np.ndarray = None,
    objective: str = "utility",
    allow_multiple_per_resource: bool = False,
    solver: str = "gurobi",
    time_limit: float = 60.0,
    mip_gap: float = 1e-6,
    verbose: bool = False,
) -> dict:
    """
    Wyznacza globalne optimum problemu alokacji zasobów w chmurze.

    Parametry:
    - t_hat: macierz (n x m) bazowych czasów wykonania podzadań bez multiplexingu
    - p: wektor (m,) cen jednostkowych zasobów
    - k: lista (n,) liczby podzadań dla każdego zadania S_i
    - w_t, w_e: wagi czasu i wydatków (w_t + w_e = 1)
    - T_max, M_max: wektory limitów QoS (None oznacza brak ograniczeń)
    - objective:
        'utility' -> max sum_i u_i(a) = max sum_i (1 / C_i(a))  [MIQCP, Gurobi]
        'cost'    -> min sum_i C_i(a)                            [MILP, Gurobi lub HiGHS]
    - allow_multiple_per_resource:
        False -> a_ij in {0, 1} (zgodnie z Etapem 3 i równaniem (11) z artykułu)
        True  -> a_ij in N_0    (ogólny model z Etapu 2 / Sekcji 3 artykułu)
    - solver: 'gurobi' lub 'highs'
    """
    t_hat = np.asarray(t_hat, dtype=float)
    p = np.asarray(p, dtype=float)
    n, _ = t_hat.shape

    if T_max is None:
        T_max = np.full(n, np.inf, dtype=float)
    else:
        T_max = np.asarray(T_max, dtype=float)

    if M_max is None:
        M_max = np.full(n, np.inf, dtype=float)
    else:
        M_max = np.asarray(M_max, dtype=float)

    if solver == "gurobi":
        return _solve_gurobi(
            t_hat, p, k, w_t, w_e, T_max, M_max,
            objective, allow_multiple_per_resource, time_limit, mip_gap, verbose
        )
    elif solver == "highs":
        return _solve_highs(
            t_hat, p, k, w_t, w_e, T_max, M_max,
            objective, allow_multiple_per_resource, time_limit, mip_gap
        )
    else:
        raise ValueError(f"Nieznany solver '{solver}'. Użyj 'gurobi' lub 'highs'.")


def compute_price_of_anarchy(res_nash: dict, res_opt: dict) -> dict:
    """
    Oblicza wskaźniki porównawcze między rozwiązaniem z gry (Równowaga Nasha)
    a rozwiązaniem globalnym (Optimum Społeczne):
    - PoA_utility = sum(u_opt) / sum(u_nash)  (>= 1 dla optimum użyteczności)
    - PoA_cost    = sum(C_nash) / sum(C_opt)  (>= 1 dla optimum kosztowego)
    - efficiency_gap_pct: procentowa strata użyteczności względem optimum globalnego
    """
    u_nash = float(np.sum(res_nash["u_task"]))
    u_opt = float(np.sum(res_opt["u_task"]))
    c_nash = float(np.sum(res_nash["C_task"]))
    c_opt = float(np.sum(res_opt["C_task"]))

    return {
        "sum_u_nash": u_nash,
        "sum_u_opt": u_opt,
        "sum_c_nash": c_nash,
        "sum_c_opt": c_opt,
        "poa_utility": u_opt / u_nash if u_nash > 0 else np.inf,
        "poa_cost": c_nash / c_opt if c_opt > 0 else np.inf,
        "efficiency_gap_pct": 100.0 * (u_opt - u_nash) / u_opt if u_opt > 0 else 0.0,
    }
