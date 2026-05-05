"""
Modelo SIR estocástico sobre grafo.

Estados: S=0 (Susceptible), I=1 (Infectado), R=2 (Recuperado)
"""

import numpy as np
import networkx as nx
from tqdm import tqdm


def _choose_seeds(G: nx.Graph, n: int, seed_mode: str, rng: np.random.Generator) -> list:
    """
    Selecciona los nodos inicialmente infectados según la estrategia indicada.

    Modos disponibles:
      "random"  → nodos aleatorios uniformes
      "hub"     → nodos de mayor grado (top-n)
      "bridge"  → nodos de mayor betweenness centrality (top-n, costoso en grafos grandes)

    Parámetros
    ----------
    G : nx.Graph
        Grafo sobre el que se simula.
    n : int
        Número de semillas.
    seed_mode : str
        Estrategia de selección.
    rng : np.random.Generator
        Generador de números aleatorios.

    Retorna
    -------
    list
        Lista de nodos inicialmente infectados.
    """
    nodes = list(G.nodes())
    if seed_mode == "hub":
        degrees = dict(G.degree())
        sorted_nodes = sorted(nodes, key=lambda v: degrees[v], reverse=True)
        return sorted_nodes[:n]
    elif seed_mode == "bridge":
        bc = nx.betweenness_centrality(G, normalized=True)
        sorted_nodes = sorted(nodes, key=lambda v: bc[v], reverse=True)
        return sorted_nodes[:n]
    else:  # "random"
        return list(rng.choice(nodes, size=min(n, len(nodes)), replace=False))


def run(
    G: nx.Graph,
    beta: float,
    gamma: float,
    initial_infected: int,
    seed_mode: str = "random",
    seed=None,
    max_steps: int = 200,
) -> dict:
    """
    Una réplica del modelo SIR estocástico sobre grafo.

    Dinámica en cada paso de tiempo discreto:
      - Nodo S: se infecta con probabilidad
          P(S→I) = 1 - (1 - β)^m
        donde m = número de vecinos en estado I.
      - Nodo I: pasa a R con probabilidad γ.

    La simulación termina cuando no quedan infectados o se alcanza max_steps.

    Parámetros
    ----------
    G : nx.Graph
        Grafo sobre el que se ejecuta la dinámica.
    beta : float
        Tasa de transmisión por contacto S-I.
    gamma : float
        Tasa de recuperación I→R.
    initial_infected : int
        Número de nodos inicialmente infectados.
    seed_mode : str
        Estrategia de selección de semillas ("random" | "hub" | "bridge").
    seed : int | None
        Semilla para reproducibilidad.
    max_steps : int
        Número máximo de pasos de tiempo.

    Retorna
    -------
    dict con:
      series : dict {S: list, I: list, R: list}
          Lista de conteos por estado en cada paso.
      infection_time : dict {nodo: paso | None}
          Paso en que cada nodo fue infectado (None si nunca).
      peak_time : int
          Paso con máximo número de infectados.
      final_size : float
          Fracción total de nodos que pasaron por I (= R al final / N).
    """
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    N = len(nodes)
    node_idx = {v: i for i, v in enumerate(nodes)}

    # Estado inicial: todos S
    state = np.zeros(N, dtype=int)  # 0=S, 1=I, 2=R
    infection_time_arr = np.full(N, None, dtype=object)

    seeds = _choose_seeds(G, initial_infected, seed_mode, rng)
    for v in seeds:
        state[node_idx[v]] = 1
        infection_time_arr[node_idx[v]] = 0

    series_S, series_I, series_R = [], [], []

    for t in range(max_steps):
        counts = np.bincount(state, minlength=3)
        series_S.append(int(counts[0]))
        series_I.append(int(counts[1]))
        series_R.append(int(counts[2]))

        if counts[1] == 0:
            break

        new_state = state.copy()

        # Transiciones I → R
        infected_mask = state == 1
        recover = rng.random(N) < gamma
        new_state[infected_mask & recover] = 2

        # Transiciones S → I
        susceptible_mask = state == 0
        sus_indices = np.where(susceptible_mask)[0]

        for idx in sus_indices:
            v = nodes[idx]
            m = sum(1 for nb in G.neighbors(v) if state[node_idx[nb]] == 1)
            if m > 0:
                p_infect = 1.0 - (1.0 - beta) ** m
                if rng.random() < p_infect:
                    new_state[idx] = 1
                    infection_time_arr[idx] = t + 1

        state = new_state

    # Paso final
    counts = np.bincount(state, minlength=3)
    series_S.append(int(counts[0]))
    series_I.append(int(counts[1]))
    series_R.append(int(counts[2]))

    peak_time = int(np.argmax(series_I))
    final_size = (N - series_S[-1]) / N  # fracción que pasó por I

    infection_time = {v: infection_time_arr[node_idx[v]] for v in nodes}

    return {
        "series": {"S": series_S, "I": series_I, "R": series_R},
        "infection_time": infection_time,
        "peak_time": peak_time,
        "final_size": final_size,
    }


def run_batch(
    G: nx.Graph,
    beta: float,
    gamma: float,
    initial_infected: int,
    seed_mode: str,
    n_sims: int,
    seed=None,
    max_steps: int = 200,
) -> dict:
    """
    Ejecuta n_sims réplicas independientes del modelo SIR.

    Calcula media y desviación estándar de S(t), I(t), R(t) a lo largo
    del tiempo, alineando series de distinta longitud con padding al valor final.

    Parámetros
    ----------
    G : nx.Graph
        Grafo de simulación.
    beta, gamma, initial_infected, seed_mode, max_steps : ver run()
    n_sims : int
        Número de réplicas Monte Carlo.
    seed : int | None
        Semilla base; cada réplica usa seed + i para independencia.

    Retorna
    -------
    dict con:
      S_mean, I_mean, R_mean : np.ndarray  (media en cada paso)
      S_std, I_std, R_std   : np.ndarray  (desviación estándar)
      peak_times            : list[int]
      final_sizes           : list[float]
      peak_time_mean        : float
      final_size_mean       : float
      peak_time_std         : float
      final_size_std        : float
    """
    all_S, all_I, all_R = [], [], []
    peak_times, final_sizes = [], []

    base_seed = int(seed) if seed is not None else 0

    for i in tqdm(range(n_sims), desc=f"  SIR ({seed_mode})", leave=False):
        result = run(G, beta, gamma, initial_infected, seed_mode, base_seed + i, max_steps)
        all_S.append(result["series"]["S"])
        all_I.append(result["series"]["I"])
        all_R.append(result["series"]["R"])
        peak_times.append(result["peak_time"])
        final_sizes.append(result["final_size"])

    # Padding: igualar longitud con último valor
    max_len = max(len(s) for s in all_S)

    def pad(series_list):
        padded = []
        for s in series_list:
            p = s + [s[-1]] * (max_len - len(s))
            padded.append(p)
        return np.array(padded, dtype=float)

    S_arr = pad(all_S)
    I_arr = pad(all_I)
    R_arr = pad(all_R)

    return {
        "S_mean": S_arr.mean(axis=0),
        "I_mean": I_arr.mean(axis=0),
        "R_mean": R_arr.mean(axis=0),
        "S_std": S_arr.std(axis=0),
        "I_std": I_arr.std(axis=0),
        "R_std": R_arr.std(axis=0),
        "peak_times": peak_times,
        "final_sizes": final_sizes,
        "peak_time_mean": float(np.mean(peak_times)),
        "final_size_mean": float(np.mean(final_sizes)),
        "peak_time_std": float(np.std(peak_times)),
        "final_size_std": float(np.std(final_sizes)),
    }
