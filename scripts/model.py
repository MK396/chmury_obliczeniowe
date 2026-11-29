import numpy as np


def evaluate(a: np.ndarray, t_hat: np.ndarray, p: np.ndarray, w_t: float = 0.5, w_e: float = 0.5):
    """
    Oblicza dla danego profilu strategii 'a' (macierz n x m):
    - N: wektor obciążeń zasobów
    - T_mat: macierz rzeczywistych czasów wykonania t_ij
    - E_mat: macierz wydatków e_ij
    - T_task: wektor całkowitych czasów wykonania zadań T_i(a)
    - E_task: wektor całkowitych wydatków zadań E_i(a)
    - C_task: wektor kosztów C_i(a)
    - u_task: wektor użyteczności (wypłat) u_i(a)
    """
    n, m = a.shape
    N = np.sum(a, axis=0)  # Obciążenie zasobu R_j

    T_mat = np.zeros((n, m), dtype=float)
    E_mat = np.zeros((n, m), dtype=float)

    for i in range(n):
        for j in range(m):
            if a[i, j] > 0:
                # Time-sharing: czas wydłuża się proporcjonalnie do obciążenia N_j
                T_mat[i, j] = N[j] * t_hat[i, j]
                # Wydatek zależy od przydzielonej pracy i ceny jednostkowej zasobu
                E_mat[i, j] = a[i, j] * t_hat[i, j] * p[j]

    # Czas zadania to najdłuższy czas spośród jego podzadań (synchronizacja)
    T_task = np.max(T_mat, axis=1)
    # Wydatek zadania to suma wydatków na wszystkich użytych zasobach
    E_task = np.sum(E_mat, axis=1)

    # Funkcja kosztu oraz funkcja użyteczności (wypłaty gracza)
    C_task = w_t * T_task + w_e * E_task
    u_task = 1.0 / C_task

    return {
        "N": N,
        "T_mat": T_mat,
        "E_mat": E_mat,
        "T_task": T_task,
        "E_task": E_task,
        "C_task": C_task,
        "u_task": u_task,
    }


def ralloc(a: np.ndarray, i: int, p_res: int, q_res: int) -> np.ndarray:
    """
    Operator przesunięcia jednego podzadania gracza 'i' z zasobu 'p_res' na 'q_res'.
    Zgodnie z artykułem: a'_{ip} = 0, a'_{iq} = a_{ip} + a_{iq}.
    """
    a_new = a.copy()
    a_new[i, q_res] += a_new[i, p_res]
    a_new[i, p_res] = 0
    return a_new


def check_qos(eval_res: dict, T_max: np.ndarray, M_max: np.ndarray):
    """Sprawdza, czy wszystkie zadania mieszczą się w limitach czasu T_max i budżetu M_max."""
    t_ok = np.all(eval_res["T_task"] <= T_max + 1e-9)
    m_ok = np.all(eval_res["E_task"] <= M_max + 1e-9)
    return bool(t_ok and m_ok), t_ok, m_ok