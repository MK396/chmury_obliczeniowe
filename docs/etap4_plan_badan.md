# Etap 4: Optimum globalne jako punkt odniesienia i plan badań empirycznych

**Projekt:** Chmury obliczeniowe — Teoriogrowa alokacja zasobów obliczeniowych (na podstawie: Wei, Vasilakos, Zheng, Xiong, *A game-theoretic method of fair resource allocation for cloud computing services*, J. Supercomput. 54, 2010).

---

## 1. Narzędzie do wyznaczania optimum globalnego

W Etapie 3 zaimplementowaliśmy dwufazowy algorytm z artykułu (Faza 1: niezależny wybór zasobów BIP, Faza 2: mechanizm ewolucyjny prowadzący do równowagi Nasha). Żeby rzetelnie ocenić, ile system traci przez brak centralnej koordynacji, przygotowaliśmy moduł dokładnej optymalizacji globalnej `scripts/global_solver.py` oraz generator instancji `scripts/instance_generator.py`.

Narzędzie korzysta z dwóch solverów:
1. **Gurobi (`gurobipy 14.0`, solver główny):**
   - Rozwiązuje nieliniowe kryterium sumy użyteczności jako model **MIQCP** (`NonConvex = 2`) z warunkiem kwadratowym $u_i \cdot C_i \le 1$, a także liniowe kryterium łącznego kosztu jako **MILP**.
   - Darmowa licencja wbudowana w pakiet `pip` ma limit do 2000 zmiennych i ograniczeń (wystarcza dla małych i średnich instancji w wariancie binarnym, ale większe modele w wariancie $a_{ij} \in \mathbb{N}_0$ przekraczają ten limit — do pełnych badań w Etapie 5 korzystamy z darmowej licencji akademickiej).
2. **HiGHS (`scipy.optimize.milp`, solver kontrolny):**
   - Wbudowany w bibliotekę SciPy, w pełni otwarty i bez limitów licencyjnych.
   - Obsługuje wyłącznie liniowy wariant kosztowy (**MILP**). Służy jako niezależne sprawdzenie poprawności modelu względem Gurobi (jest jednak wyraźnie wolniejszy — dla instancji $6 \times 8$ potrzebuje ok. 51 s zamiast 3 s w Gurobi).

---

## 2. Sformułowanie matematyczne modelu globalnego

### 2.1. Dane wejściowe (zgodnie z Etapem 2)
* $i \in \{1, \dots, n\}$ — zadania (gracze $S_i$),
* $j \in \{1, \dots, m\}$ — zasoby obliczeniowe ($R_j$),
* $k_i \in \mathbb{N}_+$ — liczba równoległych podzadań zadania $S_i$,
* $p_j > 0$ — cena jednostkowa zasobu $R_j$ ($p_1 < p_2 < \dots < p_m$),
* $\hat{t}_{ij} > 0$ — czas wykonania jednego podzadania $S_i$ na wyłącznym zasobie $R_j$ ($\hat{t}_{i1} > \hat{t}_{i2} > \dots > \hat{t}_{im}$),
* $w_t, w_e \ge 0$, $w_t + w_e = 1$ — wagi czasu wykonania i wydatku,
* $T_i^{\max}, M_i^{\max} > 0$ — opcjonalne limity czasu (deadline) i budżetu zadania $S_i$.

### 2.2. Zmienne decyzyjne i dwa warianty dziedziny
* $a_{ij}$ — liczba podzadań zadania $S_i$ przydzielonych do zasobu $R_j$:
  * **Wariant podstawowy (`allow_multiple_per_resource = False`):** $a_{ij} \in \{0, 1\}$. W fazie BIP artykułu (równanie 11, s. 259) oraz w Definicjach 1–2 autorzy dopuszczają najwyżej jedno podzadanie danego zadania na zasób. Ten sam zbiór strategii był użyty w Etapie 3, więc porównanie mierzy wyłącznie stratę wynikającą z braku koordynacji.
  * **Wariant ogólny (`allow_multiple_per_resource = True`):** $a_{ij} \in \{0, 1, \dots, k_i\}$, zgodnie z ogólnym zapisem z Sekcji 3 artykułu i Etapu 2. Pozwala sprawdzić, ile zyskuje system po zniesieniu ograniczenia $a_{ij} \le 1$.
* $z_{ij} \in \{0, 1\}$ — zmienna wskazująca, czy zadanie $S_i$ korzysta z zasobu $R_j$ (w wariancie binarnym $z_{ij} \equiv a_{ij}$),
* $N_j \ge 0$ — obciążenie zasobu $R_j$,
* $T_i \ge 0, E_i \ge 0, C_i > 0, u_i > 0$ — czas, wydatek, koszt ważony i użyteczność zadania $S_i$.

### 2.3. Ograniczenia i linearyzacja (Big-M)

1. **Rozdzielenie wszystkich podzadań:**
   $$\sum_{j=1}^{m} a_{ij} = k_i \qquad \forall i \in \{1, \dots, n\}$$

2. **Powiązanie ze wskaźnikiem użycia zasobu (dla wariantu $a_{ij} \in \mathbb{N}_0$):**
   $$z_{ij} \le a_{ij} \le k_i \cdot z_{ij} \qquad \forall i, j$$

3. **Obciążenie zasobów:**
   $$N_j = \sum_{i=1}^{n} a_{ij} \qquad \forall j \in \{1, \dots, m\}$$

4. **Czas wykonania zadania $T_i = \max_{j: a_{ij} > 0} (\hat{t}_{ij} N_j)$ (metoda Big-M):**
   $$T_i \ge \hat{t}_{ij} N_j - M_{ij}(1 - z_{ij}) \qquad \forall i, j$$
   gdzie $M_{ij} = \hat{t}_{ij}(n - 1)$ w wariancie binarnym lub $M_{ij} = \hat{t}_{ij}\left(\sum_{l=1}^n k_l - k_i\right)$ w wariancie ogólnym. Dla $z_{ij} = 1$ nierówność wymusza $T_i \ge \hat{t}_{ij} N_j$, natomiast dla $z_{ij} = 0$ staje się nieaktywna.

5. **Wydatek, koszt ważony i limity QoS:**
   $$E_i = \sum_{j=1}^{m} p_j \hat{t}_{ij} a_{ij} \le M_i^{\max}, \qquad T_i \le T_i^{\max}, \qquad C_i = w_t T_i + w_e E_i \qquad \forall i$$
   W odróżnieniu od algorytmu z Etapu 3 (który sprawdzał limity dopiero po zakończeniu ewolucji), tutaj ograniczenia QoS są wprost częścią modelu optymalizacyjnego.

6. **Związek użyteczności z kosztem (w modelu MIQCP):**
   $$u_i \cdot C_i \le 1 \qquad \forall i$$
   Przy maksymalizacji sumy $u_i$ warunek w optimum zawsze przyjmuje równość ($u_i = 1 / C_i$).

### 2.4. Funkcje celu i miary porównania

* **Kryterium główne — suma użyteczności (MIQCP):** $\max_a \sum_{i=1}^n u_i(a)$ (odpowiada wartości *Total utility* z Tabeli 4 artykułu).
* **Kryterium pomocnicze — łączny koszt (MILP):** $\min_a \sum_{i=1}^n C_i(a)$.
* **Miary porównania z równowagą $a^{\text{NE}}$ wyznaczoną przez algorytm z Etapu 3:**
  * empiryczny stosunek jakości (Cena Anarchii dla wyznaczonej równowagi): $\text{PoA}_u = \frac{\sum_i u_i(a^*)}{\sum_i u_i(a^{\text{NE}})} \ge 1$ (analogicznie dla kosztu: $\frac{\sum_i C_i(a^{\text{NE}})}{\sum_i C_i(a^*)}$),
  * procentowa strata użyteczności: $\Delta_u = \frac{\sum_i u_i(a^*) - \sum_i u_i(a^{\text{NE}})}{\sum_i u_i(a^*)} \cdot 100\%$,
  * odsetek rozwiązań dopuszczalnych (mieszczących się w limitach QoS), czas obliczeń i liczba kroków ewolucji.

---

## 3. Walidacja narzędzia (`scripts/run_etap4_validation.py`)

| Scenariusz | BIP $\sum u_i$ | Nash (Etap 3) $\sum u_i$ | Optimum ($a_{ij}\in\{0,1\}$) | $\text{PoA}_u$ (strata) | Optimum ($a_{ij}\in\mathbb{N}_0$) | Kontrola |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Przykład z artykułu** ($3 \times 5$) | 0.2545 | 0.2668 | **0.2710** (47 ms) | **1.016** (1.6%) | 0.2863 | HiGHS (`34.04`) + pełny przegląd |
| **2. Scenariusz z Etapu 3** ($5 \times 6$) | 0.2798 | 0.3133 | **0.3283** (0.29 s) | **1.048** (4.6%) | 0.3491 | HiGHS (`76.968`) |
| **3. Ciasny deadline** ($T_{\max}=[7.5, 8.0, 7.5]$) | łamie QoS | łamie QoS | brak rozwiązania | — | **0.2829** ($T=[6,6,7]$) | pełny przegląd |
| **4. Instancja losowa** ($6 \times 8, \rho=1.75$) | 0.3425 | 0.4567 | **0.5303** (1.02 s) | **1.161** (13.9%) | 0.5383 | HiGHS (`88.0817`) |

**Wnioski z walidacji:**
* Wyniki Gurobi zgadzają się z HiGHS we wszystkich scenariuszach, a w małych scenariuszach 1 i 3 także z pełnym przeglądem wszystkich kombinacji.
* Strata użyteczności wynikająca z braku koordynacji rośnie z rozmiarem: od 1.6% w przykładzie z artykułu do 13.9% w instancji $6 \times 8$. Jednocześnie w tej samej instancji $6 \times 8$ równowaga Nasha jest bardzo bliska optimum kosztowego ($\sum C_i = 88.43$ wobec $88.08$) — wybór globalnego kryterium wyraźnie wpływa na ocenę jakości równowagi.
* W scenariuszu 3 przy $a_{ij} \in \{0, 1\}$ nie istnieje żadna dopuszczalna alokacja, ale po zniesieniu ograniczenia $a_{ij} \le 1$ solver znajduje rozwiązanie spełniające wszystkie terminy.

---

## 4. Plan badań empirycznych (4 eksperymenty)

Wszystkie instancje losowe generujemy funkcją `generate_instance()` z zachowaniem monotoniczności $p_1 < \dots < p_m$ oraz $\hat{t}_{i1} > \dots > \hat{t}_{im}$. Każdą konfigurację powtarzamy na 15–20 instancjach ze stałymi ziarnami (`seed = 1..20`) i raportujemy średnią oraz odchylenie standardowe.

### Badane parametry i zakresy

| Parametr | Symbol | Zakres w badaniach | Wartość bazowa |
| :--- | :---: | :--- | :---: |
| Rozmiar problemu | $n \times m$ | $3\times 4,\; 4\times 6,\; 6\times 8,\; 8\times 10,\; 10\times 12$ | $6 \times 8$ |
| Obciążenie zasobów | $\rho = \frac{\sum k_i}{m}$ | $\{0.75, 1.0, 1.5, 2.0, 2.5\}$ | $1.5$ |
| Waga czasu ($w_e = 1 - w_t$) | $w_t$ | $\{0, 0.2, 0.4, 0.5, 0.6, 0.8, 1\}$ | $0.5$ |
| Rozpiętość cen zasobów | $p_m / p_1$ | $\{1.5, 3, 6\}$ | $2.5$ |
| Rozpiętość czasów wykonania | $\hat{t}_{i1} / \hat{t}_{im}$ | $\{1.5, 3, 6\}$ | $2.5$ |
| Zapas limitu czasu (względem BIP) | $\alpha_T$ | $\{2, 2.25, 2.5, 2.75, 3\}$ | brak limitu |
| Zapas limitu budżetu (względem BIP) | $\alpha_M$ | $\{1, 1.1, 1.25, 1.5, 2\}$ | brak limitu |
| Dziedzina zmiennych | $a_{ij}$ | $\{0, 1\}$ (główna), $\mathbb{N}_0$ (porównawczo) | $\{0, 1\}$ |

*(Uwaga: dla rozmiaru bazowego $6 \times 8$ minimalne możliwe obciążenie przy $k_i \ge 1$ wynosi $\rho = 6/8 = 0.75$).*

---

### Eksperyment 1: Równowaga a optimum globalne
* **Instancje:** przykład z artykułu ($3 \times 5$), scenariusz z Etapu 3 ($5 \times 6$) oraz 20 losowych instancji bazowych ($6 \times 8, \rho = 1.5, w_t = 0.5$).
* **Porównywane metody:** BIP, równowaga Nasha z Etapu 3 oraz oba optima globalne ($\max \sum u_i$ i $\min \sum C_i$) w wariantach $a_{ij} \in \{0, 1\}$ oraz $a_{ij} \in \mathbb{N}_0$.
* **Mierzone wielkości:** $\sum u_i$, $\sum C_i$, $\text{PoA}$ dla obu kryteriów, zysk ewolucji względem BIP oraz zysk ze zniesienia ograniczenia $a_{ij} \le 1$.
* **Hipoteza H1:** *Faza ewolucyjna wyraźnie poprawia wynik BIP, ale nie osiąga optimum globalnego ($\text{PoA}_u > 1$). Względem łącznego kosztu $\sum C_i$ strata równowagi jest mniejsza niż względem sumy użyteczności $\sum u_i$ (ponieważ funkcja $1/C_i$ silnie premiuje bardzo niski koszt pojedynczych zadań).*

### Eksperyment 2: Wpływ tłoku ($\rho$) i rozmiaru problemu ($n \times m$)
* **Konfiguracja:**
  * Część A (tłok): $6 \times 8$, $\rho \in \{0.75, 1.0, 1.5, 2.0, 2.5\}$, po 15 instancji na punkt.
  * Część B (rozmiar): pary $n \times m$ od $3 \times 4$ do $10 \times 12$ przy $\rho = 1.5$. Limit czasu solvera wynosi 60 s — w razie jego osiągnięcia podajemy lukę MIP, a wyznaczone $\text{PoA}_u$ traktujemy jako dolne oszacowanie.
* **Mierzone wielkości:** $\text{PoA}_u$, liczba kroków ewolucji, czas obliczeń solvera i algorytmu ewolucyjnego.
* **Hipoteza H2:** *Im większe obciążenie $\rho$, tym więcej kolizji na szybkich zasobach i wyższa strata $\text{PoA}_u$. Czas obliczeń dokładnego solvera rośnie gwałtownie z rozmiarem problemu (już dla $8 \times 10$ przekracza 20 s przy ok. 10% luki), podczas gdy algorytm ewolucyjny działa w milisekundach.*

### Eksperyment 3: Wagi kryterium $(w_t, w_e)$ i zróżnicowanie zasobów
* **Konfiguracja:**
  * Część A (wagi): $w_t \in \{0, 0.2, 0.4, 0.5, 0.6, 0.8, 1\}$ ($w_e = 1 - w_t$), 15 instancji $6 \times 8$.
  * Część B (profil chmury): zasoby mało ($1.5\times$), średnio ($3\times$) i silnie ($6\times$) zróżnicowane pod względem cen i szybkości.
* **Mierzone wielkości:** $\text{PoA}_u$, obciążenie najszybszych zasobów, wariancja $\text{Var}(N_j)$, zysk ewolucji względem BIP.
* **Hipoteza H3:** *Wzrost wagi czasu ($w_t \to 1$) oraz większa rozpiętość szybkości maszyn nasilają konkurencję o najszybsze zasoby i zwiększają $\text{PoA}_u$. Przypadek $w_t = 0$ stanowi zarazem test kontrolny: wydatek $e_{ij} = a_{ij} \hat{t}_{ij} p_j$ nie zależy od obciążenia $N_j$, więc gra nie ma konfliktu i musi wyjść $\text{PoA}_u = 1$.*

### Eksperyment 4: Ciasne limity czasu i budżetu (QoS)
* **Konfiguracja:** Jako naturalny punkt odniesienia przyjmujemy czas $T_i^{\text{BIP}}$ i wydatek $E_i^{\text{BIP}}$, jakie zadanie osiąga samodzielnie w fazie BIP (bez współdzielenia zasobów). Na 20 instancjach $6 \times 8$ badamy osobno:
  * Wariant A (deadline): $T_i^{\max} = \alpha_T \cdot T_i^{\text{BIP}}$ dla $\alpha_T \in \{2, 2.25, 2.5, 2.75, 3\}$ (w pilotażu próg dopuszczalności wypadł między $2$ a $3$, bo współdzielenie zasobów wydłuża czas wielokrotnie).
  * Wariant B (budżet): $M_i^{\max} = \alpha_M \cdot E_i^{\text{BIP}}$ dla $\alpha_M \in \{1, 1.1, 1.25, 1.5, 2\}$.
* **Mierzone wielkości:** odsetek rozwiązań dopuszczalnych dla Etapu 3 i dla solvera oraz spadek $\sum u_i$ wywołany zawężeniem limitów.
* **Hipoteza H4:** *Ponieważ faza ewolucyjna przesuwa podzadania na inne zasoby bez kontroli budżetu, przy ciasnych limitach budżetowych ($\alpha_M \le 1.25$) algorytm z Etapu 3 często zwraca rozwiązania niedopuszczalne, mimo że poprawne rozwiązanie istnieje (w pilotażu na 8 instancjach dla $\alpha_M = 1.0$: Etap 3 — 0/8 dopuszczalnych, solver — 8/8).*
