"""
Modelo de umbral de Watts (2002) para difusión de ideas/comportamientos.
"""

import numpy as np
import networkx as nx


def run(
    G: nx.Graph,
    threshold_dist: str = "uniform",
    mu: float = 0.3,
    sigma: float = 0.1,
    initial_active: int = 5,
    seed=None,
) -> dict:
    """
    Modelo de umbral de Watts (2002): difusión binaria de comportamientos.

    Cada nodo i tiene un umbral θ_i ∈ [0, 1] asignado al inicio.
    El nodo i se activa (adopta la idea) si:
        |vecinos activos de i| / k_i  ≥  θ_i

    donde k_i es el grado de i. Nodos aislados (k_i = 0) nunca se activan.

    Proceso sincrónico: en cada paso, TODOS los nodos se evalúan en paralelo
    con el estado del paso anterior (no hay efectos de orden).

    Distribuciones de umbral disponibles:
      "uniform"  → θ_i ~ Uniform(0, 1)  (ignora mu y sigma)
      "normal"   → θ_i ~ Normal(mu, sigma²), truncada a [0, 1]
      "fixed"    → θ_i = mu para todos los nodos

    Condición de cascada global (Watts, 2002):
      Se produce cuando existe un componente vulnerable suficientemente grande.
      Nodo vulnerable: k_i * θ_i < 1, es decir, un solo vecino activo lo activa.

    Parámetros
    ----------
    G : nx.Graph
        Grafo sobre el que se ejecuta la dinámica.
    threshold_dist : str
        Distribución de umbrales ("uniform" | "normal" | "fixed").
    mu : float
        Media del umbral (usada en "normal" y "fixed").
    sigma : float
        Desviación estándar del umbral (usada en "normal").
    initial_active : int
        Número de nodos semilla (activos en t=0), elegidos aleatoriamente.
    seed : int | None
        Semilla para reproducibilidad.

    Retorna
    -------
    dict con:
      cascade_size        : float   (fracción final de nodos activos)
      is_global           : bool    (True si cascade_size > 0.10)
      activation_sequence : list[set]  (conjunto de nodos activados en cada paso)
      steps_to_convergence: int     (pasos hasta que no hay nuevas activaciones)
      thresholds          : dict    {nodo: θ_i}
    """
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    N = len(nodes)
    node_idx = {v: i for i, v in enumerate(nodes)}

    # Asignar umbrales
    if threshold_dist == "uniform":
        theta = rng.uniform(0.0, 1.0, size=N)
    elif threshold_dist == "normal":
        raw = rng.normal(mu, sigma, size=N)
        theta = np.clip(raw, 0.0, 1.0)
    else:  # "fixed"
        theta = np.full(N, mu)

    thresholds = {v: float(theta[node_idx[v]]) for v in nodes}

    # Estado inicial
    active = np.zeros(N, dtype=bool)
    seed_nodes = list(rng.choice(nodes, size=min(initial_active, N), replace=False))
    for v in seed_nodes:
        active[node_idx[v]] = True

    activation_sequence = [set(seed_nodes)]

    for _step in range(N):  # máximo N pasos (convergencia garantizada)
        new_active = active.copy()
        newly_activated = set()

        for i, v in enumerate(nodes):
            if active[i]:
                continue  # ya activo
            k_i = G.degree(v)
            if k_i == 0:
                continue  # nodo aislado

            active_neighbors = sum(
                1 for nb in G.neighbors(v) if active[node_idx[nb]]
            )
            if active_neighbors / k_i >= theta[i]:
                new_active[i] = True
                newly_activated.add(v)

        active = new_active

        if not newly_activated:
            break  # convergencia
        activation_sequence.append(newly_activated)

    cascade_size = float(active.sum() / N)
    is_global = cascade_size > 0.10
    steps_to_convergence = len(activation_sequence) - 1  # excluye paso inicial

    return {
        "cascade_size": cascade_size,
        "is_global": is_global,
        "activation_sequence": activation_sequence,
        "steps_to_convergence": steps_to_convergence,
        "thresholds": thresholds,
    }
