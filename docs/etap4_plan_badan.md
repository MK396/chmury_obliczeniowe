# Etap 4: Narzędzie do generacji rozwiązania globalnego oraz plan badań empirycznych

**Projekt:** Chmury obliczeniowe — Teoriogrowa alokacja zasobów obliczeniowych (na podstawie: Wei, Vasilakos, Zheng, Xiong, *A game-theoretic method of fair resource allocation for cloud computing services*, J. Supercomput. 54, 2010).

---

## 1. Narzędzie do generacji rozwiązania globalnego

### 1.1. Wybór solverów i architektura

W Etapie 3 zaimplementowano dwufazowy algorytm z artykułu (Faza 1: niezależna optymalizacja BIP, Faza 2: mechanizm ewolucyjny prowadzący do równowagi Nasha). Aby ocenić jakość rozwiązań zdecentralizowanych (samolubnych graczy) względem **optimum społecznego (globalnego)**, w Etapie 4 przygotowano moduł dokładnej optymalizacji globalnej `scripts/global_solver.py` wspierany przez deterministyczny generator instancji `scripts/instance_generator.py`.

Zastosowano dwa silniki optymalizacyjne:
1. **Gurobi (`gurobipy`, główny solver):**
   - Rozwiązuje dokładnie zarówno liniowy model **MILP** (dla kryterium sumy kosztów), jak i nieliniowy, niewypukły model **MIQCP** (`NonConvex=2`) dla kryterium sumy użyteczności (poprzez dokładne ograniczenie dwuliniowe $u_i \cdot C_i \le 1$).
   - Wbudowana darmowa licencja ograniczona (do 2000 zmiennych i 2000 ograniczeń) pozwala na bezproblemowe rozwiązywanie wszystkich planowanych instancji badawczych ($n \le 12, m \le 10$); przy licencji akademickiej brak limitu rozmiaru.
2. **SciPy HiGHS (`scipy.optimize.milp`, solver zapasowy — open-source):**
   - Rozwiązuje dokładnie liniowy model **MILP** ($\min \sum_i C_i$) bez limitów licencyjnych, służąc jako niezależna walidacja poprawności modelu oraz narzędzie zapasowe dla dużych instancji kosztowych.

---

## 2. Matematyczne sformułowanie problemu optymalizacji globalnej

### 2.1. Dane wejściowe (spójne z Etapem 2)
* $i \in \{1, \dots, n\}$ — zadania (gracze $S_i$),
* $j \in \{1, \dots, m\}$ — zasoby obliczeniowe ($R_j$),
* $k_i \in \mathbb{N}_+$ — liczba równoległych podzadań zadania $S_i$,
* $p_j > 0$ — cena jednostkowa zasobu $R_j$ ($p_1 < p_2 < \dots < p_m$),
* $\hat{t}_{ij} > 0$ — bazowy czas wykonania jednego podzadania $S_i$ na zasobie $R_j$ bez multiplexingu ($\hat{t}_{i1} > \hat{t}_{i2} > \dots > \hat{t}_{im}$),
* $w_t, w_e \ge 0$, $w_t + w_e = 1$ — wagi czasu wykonania i wydatku pieniężnego,
* $T_i^{\max}, M_i^{\max} > 0$ — opcjonalne limity QoS (deadline czasu wykonania oraz maksymalny budżet zadania $S_i$).

### 2.2. Zmienne decyzyjne i pomocnicze
* $a_{ij}$ — liczba podzadań zadania $S_i$ przydzielonych do zasobu $R_j$.
  * **Tryb domyślny (`allow_multiple_per_resource=False`):** $a_{ij} \in \{0, 1\}$ — zgodny z równaniem (11) i Definicjami 1–2 artykułu Wei et al. (2010) oraz implementacją Etapu 3. Zapewnia identyczną przestrzeń strategii dla uczciwego wyznaczenia Ceny Anarchii.
  * **Tryb rozszerzony (`allow_multiple_per_resource=True`):** $a_{ij} \in \{0, 1, \dots, k_i\}$ — zgodny z ogólną definicją z Sekcji 3 artykułu i Etapu 2 (pozwala zbadać potencjalny zysk ze zdjęcia ograniczenia „maks. 1 podzadanie zadania na zasób”).
* $z_{ij} \in \{0, 1\}$ — binarny wskaźnik aktywności ($z_{ij} = 1 \iff a_{ij} \ge 1$; w trybie binarnym $z_{ij} \equiv a_{ij}$),
* $N_j \ge 0$ — całkowite obciążenie zasobu $R_j$,
* $T_i \ge 0$ — całkowity czas wykonania zadania $S_i$,
* $E_i \ge 0$ — całkowity wydatek pieniężny zadania $S_i$,
* $C_i > 0$ — ważony koszt zadania $S_i$,
* $u_i > 0$ — użyteczność (wypłata) zadania $S_i$.

### 2.3. Ograniczenia (linearyzacja Big-M)

1. **Pełny przydział podzadań:**
   $$\sum_{j=1}^{m} a_{ij} = k_i \qquad \forall i \in \{1, \dots, n\}$$

2. **Powiązanie zmiennej aktywności $z_{ij}$ (w trybie $a_{ij} \in \mathbb{N}_0$):**
   $$z_{ij} \le a_{ij} \le k_i \cdot z_{ij} \qquad \forall i, j$$

3. **Obciążenie zasobów (resource multiplexing):**
   $$N_j = \sum_{i=1}^{n} a_{ij} \qquad \forall j \in \{1, \dots, m\}$$

4. **Dokładna linearyzacja czasu wykonania zadania $T_i = \max_{j: a_{ij} > 0} (\hat{t}_{ij} N_j)$:**
   $$T_i \ge \hat{t}_{ij} N_j - M_{ij}(1 - z_{ij}) \qquad \forall i, j$$
   gdzie ciasna stała $M_{ij} = \hat{t}_{ij} \cdot N^{\max,-i}$ wynosi $\hat{t}_{ij}(n - 1)$ w trybie binarnym lub $\hat{t}_{ij}\left(\sum_{l=1}^n k_l - k_i\right)$ w trybie ogólnym. Gdy $z_{ij} = 1$, wymuszane jest $T_i \ge \hat{t}_{ij} N_j$; gdy $z_{ij} = 0$, ograniczenie jest nieaktywne (prawa strona $\le 0$).

5. **Wydatek i ważony koszt zadania:**
   $$E_i = \sum_{j=1}^{m} p_j \hat{t}_{ij} a_{ij}, \qquad C_i = w_t T_i + w_e E_i \qquad \forall i$$

6. **Ograniczenia jakości usług (QoS):**
   $$T_i \le T_i^{\max}, \qquad E_i \le M_i^{\max} \qquad \forall i$$

7. **Zależność użyteczności od kosztu (dla kryterium użyteczności, MIQCP):**
   $$u_i \cdot C_i \le 1 \qquad \forall i$$
   Przy maksymalizacji $\sum_i u_i$ nierówność jest zawsze aktywna w optimum ($u_i = 1 / C_i$).

### 2.4. Kryteria optymalizacji globalnej i metryki porównawcze

* **Kryterium główne (dobrobyt społeczny / Social Welfare — MIQCP):**
  $$\max_{a} \sum_{i=1}^{n} u_i(a) = \max_{a} \sum_{i=1}^{n} \frac{1}{C_i(a)}$$
  Bezpośrednio odpowiada sumie użyteczności analizowanej w artykule (Tabela 4) oraz w Etapie 3.
* **Kryterium pomocnicze (łączny koszt systemu — MILP):**
  $$\min_{a} \sum_{i=1}^{n} C_i(a)$$

Do porównania wyników gry (Etap 3: $a^{\text{NE}}$) z optimum globalnym (Etap 4: $a^*$) definiujemy:
* **Cenę Anarchii dla użyteczności:** $\text{PoA}_u = \frac{\sum_i u_i(a^*)}{\sum_i u_i(a^{\text{NE}})} \ge 1$ oraz **procentową stratę efektywności:** $\Delta_u = \frac{\sum_i u_i(a^*) - \sum_i u_i(a^{\text{NE}})}{\sum_i u_i(a^*)} \cdot 100\%$,
* **Cenę Anarchii dla kosztu:** $\text{PoA}_C = \frac{\sum_i C_i(a^{\text{NE}})}{\sum_i C_i(a^*)} \ge 1$,
* **Wskaźnik dopuszczalności QoS (Feasibility Rate):** odsetek instancji, dla których metoda zwraca rozwiązanie spełniające $T_i \le T_i^{\max}$ i $E_i \le M_i^{\max}$,
* **Czas obliczeń** oraz **liczbę kroków ewolucyjnych**.

---

## 3. Walidacja narzędzia (testy poprawności przed Etapem 5)

Poprawność solvera zweryfikowano skryptem `scripts/run_etap4_validation.py` na scenariuszach z Etapu 3 oraz małej instancji losowej:

| Scenariusz | BIP $\sum u_i$ | Nash (Etap 3) $\sum u_i$ | Gurobi $\max \sum u_i$ ($a_{ij}\in\{0,1\}$) | $\text{PoA}_u$ (strata) | Gurobi $\max \sum u_i$ ($a_{ij}\in\mathbb{N}_0$) | Zgodność Gurobi vs HiGHS ($\min \sum C_i$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Artykuł Wei et al.** ($n=3, m=5$) | 0.2545 | 0.2668 | **0.2710** (47 ms) | **1.0159** (1.56%) | 0.2863 | 100% (`34.0400`) + 100% zgodności z brute-force |
| **2. Rozszerzony Etap 3** ($n=5, m=6$) | 0.2798 | 0.3133 | **0.3283** (288 ms) | **1.0479** (4.57%) | 0.3491 | 100% (`76.9680`) |
| **3. Brzegowy QoS** ($T_{\max}=[7.5, 8.0, 7.5]$) | narusza QoS | narusza QoS | `INFEASIBLE` | — | — | Potwierdzony brak rozwiązania dopuszczalnego |
| **4. Losowy test** ($n=6, m=8, \rho=1.75$) | 0.3425 | 0.4567 | **0.5303** (1.02 s) | **1.1612** (13.89%) | 0.5383 | 100% (`88.0817`) |

Walidacja potwierdziła pełną poprawność modelu matematycznego (100% zgodności z pełnym przeglądem przestrzeni rozwiązań oraz identyczne wyniki dla Gurobi i HiGHS).

---

## 4. Plan badań empirycznych (4 eksperymenty pod Etap 5)

Wszystkie badania zostaną przeprowadzone z użyciem deterministycznego generatora instancji (`scripts/instance_generator.py`) ze stałym zestawem ziaren losowych (`seed = 1..20` dla każdej konfiguracji parametrów), aby zapewnić pełną powtarzalność oraz możliwość wyznaczenia średnich i odchyleń standardowych (przedziałów ufności).

### Zestawienie badanych parametrów i zakresów zmienności

| Parametr | Symbol | Zakres zmienności | Domyślna wartość bazowa |
| :--- | :---: | :--- | :---: |
| Liczba zadań (graczy) | $n$ | $\{3, 5, 7, 9, 12\}$ | $6$ |
| Liczba zasobów chmurowych | $m$ | $\{5, 6, 8, 10\}$ | $8$ |
| Współczynnik obciążenia (tłoku) | $\rho = \frac{\sum k_i}{m}$ | $\{0.5, 1.0, 1.5, 2.0, 2.5\}$ | $1.5$ |
| Waga czasu ($w_e = 1 - w_t$) | $w_t$ | $\{0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0\}$ | $0.5$ |
| Zróżnicowanie cen zasobów | $p_m / p_1$ | $\{1.5, 3.0, 6.0\}$ | $2.5$ |
| Zróżnicowanie szybkości zasobów | $\hat{t}_{i1} / \hat{t}_{im}$ | $\{1.5, 3.0, 6.0\}$ | $2.5$ |
| Współczynnik zapasu limitów QoS | $\alpha_T, \alpha_M$ | $\{1.05, 1.15, 1.30, 1.50, 2.00\}$ | $\infty$ (bez limitów) |
| Dziedzina alokacji | $a_{ij}$ | $\{0, 1\}$ (główny) vs $\mathbb{N}_0$ (porównawczy) | $\{0, 1\}$ |

---

### Eksperyment 1: Analiza porównawcza na instancjach referencyjnych i losowych (BIP vs Nash vs Optimum Globalne)
* **Cel:** Szczegółowe porównanie trzech metod: niezależnej optymalizacji BIP (Faza 1), mechanizmu ewolucyjnego / Równowagi Nasha (Etap 3) oraz Optimum Globalnego (Etap 4: $\max \sum u_i$ oraz $\min \sum C_i$, w trybie $a_{ij} \in \{0,1\}$ i $a_{ij} \in \mathbb{N}_0$).
* **Konfiguracja:** Scenariusz bazowy z artykułu Wei et al. ($n=3, m=5$), scenariusz rozszerzony ($n=5, m=6$) oraz 20 losowych instancji o parametrach bazowych ($n=6, m=8, \rho=1.5, w_t=0.5$).
* **Mierzone metryki:** $\sum u_i$, $\sum C_i$, $\text{PoA}_u$, $\text{PoA}_C$, procentowa poprawa względem BIP, zysk ze zdjęcia ograniczenia $a_{ij} \le 1$.
* **Hipoteza H1:** *Mechanizm ewolucyjny z artykułu znacząco poprawia dobrobyt społeczny względem niezależnego BIP, jednak ze względu na brak centralnej koordynacji i kryterium lokalnego SPELR/GELR osiąga rozwiązanie gorsze od optimum globalnego ($\text{PoA}_u > 1$). Ponadto kryterium $\max \sum u_i$ może faworyzować silne obniżenie kosztu wybranych zadań kosztem nieco wyższej sumy kosztów $\sum C_i$ niż w optimum kosztowym.*

---

### Eksperyment 2: Wpływ stopnia zatłoczenia zasobów ($\rho$) i skali problemu ($n, m$)
* **Cel:** Zbadanie, jak nasilenie rywalizacji o zasoby (multiplexing) oraz rosnący rozmiar sieci chmurowej wpływają na Cenę Anarchii oraz czas obliczeń obu podejść.
* **Konfiguracja:**
  * Część A (tłok): stałe $m = 8$, zmienne $\rho \in \{0.5, 1.0, 1.5, 2.0, 2.5\}$ (poprzez skalowanie liczby podzadań przy $n = 6$), po 15 instancji na punkt.
  * Część B (skala): $n \in \{3, 5, 7, 9, 12\}$ przy $m = 8$ i $\rho = 1.5$, limit czasu solvera $T_{\text{lim}} = 30\text{ s}$.
* **Mierzone metryki:** $\text{PoA}_u$, $\Delta_u [\%]$, liczba kroków ewolucyjnych, czas obliczeń algorytmu ewolucyjnego vs Gurobi (MIQCP/MILP) i HiGHS (MILP).
* **Hipoteza H2:** *Wraz ze wzrostem współczynnika obciążenia $\rho$ rośnie intensywność multiplexingu i rozbieżność między równowagą Nasha a optimum globalnym (wzrost $\text{PoA}_u$). Czas obliczeń dokładnego solvera (MIQCP/MILP) rośnie wykładniczo względem rozmiaru problemu, podczas gdy algorytm ewolucyjny z Etapu 3 zachowuje czas rzędu milisekund.*

---

### Eksperyment 3: Wpływ wag kryterium $(w_t, w_e)$ oraz heterogeniczności zasobów $(p_j, \hat{t}_{ij})$
* **Cel:** Zbadanie wrażliwości jakości rozwiązań i poziomu rywalizacji na preferencje użytkowników (czas vs pieniądz) oraz zróżnicowanie sprzętowo-cenowe chmury.
* **Konfiguracja:**
  * Część A (wagi): $w_t \in \{0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0\}$ ($w_e = 1 - w_t$) przy stałych $n=6, m=8, \rho=1.5$, po 15 instancji.
  * Część B (heterogeniczność): 3 profile chmury — jednorodna ($p_m/p_1 = 1.5, \hat{t}_{i1}/\hat{t}_{im} = 1.5$), umiarkowana ($3.0 / 3.0$) i silnie heterogeniczna ($6.0 / 6.0$).
* **Mierzone metryki:** $\text{PoA}_u$, średnie obciążenie najszybszych zasobów, wariancja obciążenia $\text{Var}(N_j)$, zysk z ewolucji względem BIP.
* **Hipoteza H3:** *Gdy rośnie waga czasu ($w_t \to 1$) oraz heterogeniczność wydajności zasobów, gracze silniej rywalizują o najszybsze maszyny w fazie BIP, co generuje silny efekt multiplexingu i wyższą Cenę Anarchii. Dla priorytetu wydatku ($w_e \to 1$, czyli $w_t = 0$) konflikt praktycznie zanika, ponieważ wydatek $e_{ij} = a_{ij} \hat{t}_{ij} p_j$ nie zależy od obciążenia $N_j$ — wówczas BIP, Równowaga Nasha i Optimum Globalne powinny się pokrywać ($\text{PoA}_u \approx 1$).*

---

### Eksperyment 4: Wpływ restrykcyjności ograniczeń QoS ($T_i^{\max}, M_i^{\max}$)
* **Cel:** Ocena odporności algorytmu ewolucyjnego z artykułu (który sprawdza QoS dopiero *po* zakończeniu ewolucji) w porównaniu do globalnego solvera (który uwzględnia ograniczenia QoS *bezpośrednio* w trakcie optymalizacji).
* **Konfiguracja:** Dla 20 losowych instancji ($n=6, m=8, \rho=1.5, w_t=0.5$) najpierw wyznaczane jest referencyjne optimum bez ograniczeń, a następnie nakładane są limity:
  * Wariant 4A (ciasny deadline czasu): $T_i^{\max} = \alpha_T \cdot T_i^{\text{ref}}$ dla $\alpha_T \in \{1.05, 1.15, 1.30, 1.50, 2.00\}$, $M_i^{\max} = \infty$.
  * Wariant 4B (ciasny budżet): $M_i^{\max} = \alpha_M \cdot E_i^{\text{ref}}$ dla $\alpha_M \in \{1.05, 1.15, 1.30, 1.50, 2.00\}$, $T_i^{\max} = \infty$.
* **Mierzone metryki:** Odsetek instancji z rozwiązaniem dopuszczalnym (**Feasibility Rate**) dla Etapu 3 vs Etapu 4, średnia skala naruszenia QoS w Etapie 3, koszt spełnienia QoS (spadek $\sum u_i$ względem rozwiązania bez ograniczeń).
* **Hipoteza H4:** *Przy ciasnych limitach czasu ($\alpha_T \le 1.30$) lub budżetu ($\alpha_M \le 1.30$) algorytm ewolucyjny w znacznym odsetku przypadków narusza warunki QoS (mimo znalezienia równowagi Nasha), podczas gdy solver globalny potrafi wyznaczyć rozwiązanie w pełni dopuszczalne — co ukazuje główne ograniczenie praktyczne metody z artykułu Wei et al. (2010).*
