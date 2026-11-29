from itertools import combinations
import numpy as np
from model import evaluate, ralloc


def independent_optimization(
    t_hat: np.ndarray,
    p: np.ndarray,
    k: list,
    w_t: float = 0.5,
    w_e: float = 0.5,
    T_max: np.ndarray = None,
    M_max: np.ndarray = None,
) -> np.ndarray:
    """
    FAZA 1 (Sekcja 4 artykułu): Optymalizacja niezależna (BIP).
    Każdy gracz S_i dobiera k_i zasobów (po maks. 1 podzadaniu na zasób),
    ignorując innych graczy (zakładając N_j = 1).
    """
    n, m = t_hat.shape
    if T_max is None:
        T_max = np.full(n, np.inf)
    if M_max is None:
        M_max = np.full(n, np.inf)

    a_init = np.zeros((n, m), dtype=int)

    for i in range(n):
        best_cost = np.inf
        best_vec = None

        # Przegląd wszystkich dopuszczalnych przydziałów k[i] podzadań na m zasobów (b_{sj} in {0,1}, sum_s b_{sj} <= 1)
        for chosen_resources in combinations(range(m), k[i]):
            vec = np.zeros(m, dtype=int)
            vec[list(chosen_resources)] = 1

            # Obliczenie czasu i kosztu przy założeniu braku multiplexingu (N_j = 1)
            t_exec = np.max(t_hat[i, list(chosen_resources)])
            e_exp = np.sum(t_hat[i, list(chosen_resources)] * p[list(chosen_resources)])

            if t_exec <= T_max[i] + 1e-9 and e_exp <= M_max[i] + 1e-9:
                cost = w_t * t_exec + w_e * e_exp
                if cost < best_cost:
                    best_cost = cost
                    best_vec = vec

        if best_vec is None:
            raise ValueError(f"Brak dopuszczalnego rozwiązania początkowego QoS dla zadania S_{i+1}!")
        a_init[i] = best_vec

    return a_init


def min_single(a: np.ndarray, i: int, p_res: int, t_hat: np.ndarray, p: np.ndarray, w_t: float, w_e: float) -> int:
    """
    Algorytm 1 (Tabela 1): Minimalizacja SPELR (Single Participant Efficiency Loss of a Reallocation).
    Szuka dla gracza 'i' zasobu docelowego 'q', który maksymalnie poprawi jego własną użyteczność.
    """
    _, m = a.shape
    u_before = evaluate(a, t_hat, p, w_t, w_e)["u_task"][i]

    best_spelr = 0.0
    best_q = -1

    for j in range(m):
        # Zgodnie z modelem z artykułu gracz przenosi podzadanie na wolny dla siebie zasób (a[i, j] == 0)
        if j != p_res and a[i, j] == 0:
            a_temp = ralloc(a, i, p_res, j)
            u_after = evaluate(a_temp, t_hat, p, w_t, w_e)["u_task"][i]
            spelr = u_before - u_after  # Ujemny SPELR oznacza wzrost użyteczności gracza i

            if spelr < best_spelr - 1e-12:
                best_spelr = spelr
                best_q = j

    return best_q


def min_global(a: np.ndarray, j: int, t_hat: np.ndarray, p: np.ndarray, w_t: float, w_e: float) -> int:
    """
    Algorytm 2 (Tabela 2): Minimalizacja GELR (Global Efficiency Loss of a Reallocation).
    Spośród graczy współdzielących zasób 'j' wybiera tego, którego przeniesienie da największy zysk globalny.
    """
    n, _ = a.shape
    u_sum_before = np.sum(evaluate(a, t_hat, p, w_t, w_e)["u_task"])

    # Zbiór zadań współdzielących zasób j (multiplexing task set - mts)
    mts = [k_idx for k_idx in range(n) if a[k_idx, j] > 0]

    best_gelr = np.inf
    best_task = -1

    for k_idx in mts:
        q = min_single(a, k_idx, j, t_hat, p, w_t, w_e)
        if q != -1:
            a_temp = ralloc(a, k_idx, j, q)
            u_sum_after = np.sum(evaluate(a_temp, t_hat, p, w_t, w_e)["u_task"])
            gelr = u_sum_before - u_sum_after

            if gelr < best_gelr - 1e-12:
                best_gelr = gelr
                best_task = k_idx

    return best_task


def evol_optimize(a_init: np.ndarray, t_hat: np.ndarray, p: np.ndarray, w_t: float = 0.5, w_e: float = 0.5):
    """
    Algorytm 3 (Tabela 3): Mechanizm optymalizacji ewolucyjnej.
    Zwraca finalną macierz alokacji a' oraz historię zmian użyteczności (do wykresów).
    """
    a = a_init.copy()
    n, m = a.shape

    history = [
        {
            "step": 0,
            "action": "Stan początkowy (po BIP)",
            "a": a.copy(),
            "u_task": evaluate(a, t_hat, p, w_t, w_e)["u_task"].copy(),
        }
    ]

    i = 0
    flag = True
    step_counter = 0

    while flag:
        if i == 0:
            flag = False

        eval_curr = evaluate(a, t_hat, p, w_t, w_e)
        N = eval_curr["N"]
        T_mat = eval_curr["T_mat"]

        # Zasoby gracza 'i', na których występuje multiplexing (N_j > 1)
        ms = [j for j in range(m) if a[i, j] > 0 and N[j] > 1]
        # Sortowanie malejąco według rzeczywistego czasu wykonania t_{ij}
        ms.sort(key=lambda j: T_mat[i, j], reverse=True)

        for j in ms:
            q_task = min_global(a, j, t_hat, p, w_t, w_e)
            if q_task != -1:
                p_res = min_single(a, q_task, j, t_hat, p, w_t, w_e)
                a = ralloc(a, q_task, j, p_res)
                flag = True
                step_counter += 1

                history.append(
                    {
                        "step": step_counter,
                        "action": f"S_{q_task+1}: R_{j+1} -> R_{p_res+1}",
                        "a": a.copy(),
                        "u_task": evaluate(a, t_hat, p, w_t, w_e)["u_task"].copy(),
                    }
                )

        if i == n - 1:
            if not flag:
                break
            else:
                i = 0
        else:
            i += 1

    return a, history


def verify_nash_equilibrium(a: np.ndarray, k: list, t_hat: np.ndarray, p: np.ndarray, w_t: float = 0.5, w_e: float = 0.5):
    """
    Sprawdza empirycznie definicję Równowagi Nasha:
    czy jakikolwiek gracz S_i może poprawić swoją użyteczność u_i jednostronną zmianą strategii a'_i.
    """
    n, m = a.shape
    base_u = evaluate(a, t_hat, p, w_t, w_e)["u_task"]
    deviations = []

    for i in range(n):
        for chosen_resources in combinations(range(m), k[i]):
            a_dev = a.copy()
            a_dev[i] = 0
            a_dev[i, list(chosen_resources)] = 1

            if np.array_equal(a_dev[i], a[i]):
                continue

            new_u_i = evaluate(a_dev, t_hat, p, w_t, w_e)["u_task"][i]
            if new_u_i > base_u[i] + 1e-9:
                deviations.append((i + 1, a_dev[i].tolist(), base_u[i], new_u_i))

    is_ne = len(deviations) == 0
    return is_ne, deviations