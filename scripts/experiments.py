import os
import numpy as np
import matplotlib.pyplot as plt
from model import evaluate, check_qos
from algorithms import independent_optimization, evol_optimize, verify_nash_equilibrium


def run_scenario(name: str, t_hat: np.ndarray, p: np.ndarray, k: list, w_t: float, w_e: float, T_max: np.ndarray, M_max: np.ndarray):
    print("=" * 75)
    print(f"SCENARIUSZ: {name}")
    print("=" * 75)

    # Faza 1: Optymalizacja niezależna (BIP)
    a_init = independent_optimization(t_hat, p, k, w_t, w_e, T_max, M_max)
    res_init = evaluate(a_init, t_hat, p, w_t, w_e)

    print("\n[FAZA 1] Początkowa macierz alokacji a (po BIP):")
    print(a_init)
    print("Obciążenie zasobów N_j:", res_init["N"])
    print("Rzeczywiste użyteczności początkowe u_i:", np.round(res_init["u_task"], 4))
    print("Suma użyteczności początkowych:", round(float(np.sum(res_init["u_task"])), 4))

    # Faza 2: Mechanizm ewolucyjny
    a_final, history = evol_optimize(a_init, t_hat, p, w_t, w_e)
    res_final = evaluate(a_final, t_hat, p, w_t, w_e)

    print("\n[FAZA 2] Kroki ewolucyjne:")
    for h in history:
        print(f"  Krok {h['step']}: {h['action']} | u_i = {np.round(h['u_task'], 4)} | suma = {np.sum(h['u_task']):.4f}")

    print("\nFinalna macierz alokacji a':")
    print(a_final)
    print("Finalne obciążenie zasobów N_j:", res_final["N"])
    print("Finalne czasy zadań T_i:", np.round(res_final["T_task"], 2))
    print("Finalne wydatki zadań E_i:", np.round(res_final["E_task"], 2))
    print("Finalne użyteczności u'_i:", np.round(res_final["u_task"], 4))
    print("Finalna suma użyteczności:", round(float(np.sum(res_final["u_task"])), 4))

    # Weryfikacja QoS
    qos_ok, t_ok, m_ok = check_qos(res_final, T_max, M_max)
    print(f"\n[WERYFIKACJA QoS] Spełnione: {qos_ok} (Czas <= T_max: {t_ok}, Budżet <= M_max: {m_ok})")

    # Weryfikacja Równowagi Nasha
    is_ne, deviations = verify_nash_equilibrium(a_final, k, t_hat, p, w_t, w_e)
    print(f"[RÓWNOWAGA NASHA] Czy stan a' jest Równowagą Nasha? -> {is_ne}")
    if not is_ne:
        print("  Znalezione opłacalne odchylenia:", deviations)

    return res_init, res_final, history


def plot_article_comparison(res_init, res_final, output_path):
    """Generuje wykres słupkowy porównujący użyteczności z Tabeli 4 artykułu."""
    tasks = [f"Zadanie S_{i+1}" for i in range(len(res_init["u_task"]))]
    x = np.arange(len(tasks))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.8))
    rects1 = ax.bar(x - width / 2, res_init["u_task"], width, label="Po optymalizacji niezależnej (BIP)", color="#4A777A")
    rects2 = ax.bar(x + width / 2, res_final["u_task"], width, label="Po optymalizacji ewolucyjnej (Nash)", color="#1E88E5")

    ax.set_ylabel("Użyteczność u_i(a)")
    ax.set_title("Porównanie użyteczności zadań (Reprodukcja wyników z artykułu)")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks)
    ax.set_ylim(0, max(res_final["u_task"]) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_evolution_convergence(history, output_path):
    """Generuje wykres zbieżności użyteczności w kolejnych krokach pętli ewolucyjnej."""
    steps = [h["step"] for h in history]
    total_u = [np.sum(h["u_task"]) for h in history]
    u_matrix = np.array([h["u_task"] for h in history])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Lewy wykres: suma użyteczności całego systemu
    ax1.plot(steps, total_u, marker="o", linewidth=2.2, color="#1E88E5")
    ax1.set_title("Wzrost globalnej użyteczności systemu")
    ax1.set_xlabel("Krok ewolucyjny")
    ax1.set_ylabel("Suma użyteczności ∑ u_i")
    ax1.set_xticks(steps)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Prawy wykres: użyteczności poszczególnych graczy
    for idx in range(u_matrix.shape[1]):
        ax2.plot(steps, u_matrix[:, idx], marker="s", label=f"Gracz S_{idx+1}")
    ax2.set_title("Ewolucja użyteczności poszczególnych graczy")
    ax2.set_xlabel("Krok ewolucyjny")
    ax2.set_ylabel("Użyteczność u_i")
    ax2.set_xticks(steps)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


if __name__ == "__main__":
    os.makedirs("plots", exist_ok=True)

    # --- SCENARIUSZ 1: Dokładny przykład z artykułu Wei et al. (2010) ---
    p_art = np.array([1.0, 1.2, 1.5, 1.8, 2.0])
    k_art = [2, 3, 4]
    t_hat_art = np.array([
        [6.0, 5.0, 4.0, 3.5, 3.0],
        [5.0, 4.2, 3.6, 3.0, 2.8],
        [4.0, 3.5, 3.2, 2.8, 2.4],
    ])
    res_init_1, res_final_1, hist_1 = run_scenario(
        name="1. Eksperyment bazowy z artykułu (3 zadania, 5 zasobów)",
        t_hat=t_hat_art,
        p=p_art,
        k=k_art,
        w_t=0.5,
        w_e=0.5,
        T_max=np.array([20.0, 20.0, 20.0]),
        M_max=np.array([30.0, 30.0, 30.0]),
    )
    plot_article_comparison(res_init_1, res_final_1, "plots/1_artykul_porownanie.png")

    # --- SCENARIUSZ 2: Większa sieć chmurowa z silnym konfliktem o szybkie maszyny ---
    p_big = np.array([1.0, 1.3, 1.6, 2.0, 2.4, 2.8])
    k_big = [3, 3, 4, 2, 3]
    t_hat_big = np.array([
        [8.0, 6.5, 5.2, 4.0, 3.2, 2.5],
        [7.5, 6.0, 4.8, 3.8, 3.0, 2.4],
        [6.5, 5.5, 4.5, 3.5, 2.8, 2.2],
        [9.0, 7.2, 5.8, 4.4, 3.5, 2.8],
        [7.0, 5.8, 4.6, 3.6, 2.9, 2.3],
    ])
    res_init_2, res_final_2, hist_2 = run_scenario(
        name="2. Rozszerzona symulacja (5 zadań, 6 zasobów - rozładowanie tłoku)",
        t_hat=t_hat_big,
        p=p_big,
        k=k_big,
        w_t=0.6,
        w_e=0.4,
        T_max=np.array([15.0, 15.0, 15.0, 15.0, 15.0]),
        M_max=np.array([40.0, 40.0, 40.0, 40.0, 40.0]),
    )
    plot_evolution_convergence(hist_2, "plots/2_zbieznosc_ewolucji.png")

    # --- SCENARIUSZ 3: Zbyt restrykcyjny budżet QoS (brak sprawiedliwego rozwiązania) ---
    run_scenario(
        name="3. Przypadek brzegowy - naruszenie limitów QoS",
        t_hat=t_hat_art,
        p=p_art,
        k=k_art,
        w_t=0.5,
        w_e=0.5,
        T_max=np.array([7.5, 8.0, 7.5]),   # Zbyt ciasny deadline dla zadania S_1 (ma T_1 = 9.0)
        M_max=np.array([30.0, 30.0, 30.0]),
    )