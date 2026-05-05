"""
Métricas estructurales de grafos y comparativa entre modelos.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats


def _power_law_gamma(G: nx.Graph) -> float:
    """
    Ajuste log-log de la distribución de grado P(k) ~ k^(-γ).

    Usa regresión lineal sobre log(k) vs log(P(k)) para estimar γ.
    Si el ajuste no es posible (distribución degenerada), retorna NaN.

    Fórmula: log P(k) = -γ · log(k) + const
    """
    degree_sequence = [d for _, d in G.degree() if d > 0]
    if len(degree_sequence) < 3:
        return float("nan")

    unique, counts = np.unique(degree_sequence, return_counts=True)
    prob = counts / counts.sum()

    log_k = np.log(unique.astype(float))
    log_p = np.log(prob)

    mask = np.isfinite(log_k) & np.isfinite(log_p)
    if mask.sum() < 2:
        return float("nan")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slope, _, _, _, _ = stats.linregress(log_k[mask], log_p[mask])

    return float(-slope)


def compute_all(G: nx.Graph, name: str) -> dict:
    """
    Calcula métricas estructurales completas para un grafo dado.

    Métricas calculadas:
      n_nodes, n_edges  → tamaño de la red
      density           → 2|E| / (N(N-1))
      avg_clustering    → coeficiente de clustering medio de Watts-Strogatz
      avg_path_length   → distancia media geodésica (NaN si no conexo)
      diameter          → máxima distancia geodésica (NaN si no conexo)
      avg_degree        → <k> = 2|E| / N
      max_degree        → max k_i
      min_degree        → min k_i
      n_hubs            → nodos en percentil 95 de grado
      power_law_gamma   → exponente γ de P(k) ~ k^(-γ)
      is_small_world    → bool

    Condición formal small-world (Watts & Strogatz, 1998):
      C >> C_random  Y  L ≈ L_random
      donde:
        C_random ≈ <k> / N
        L_random ≈ ln(N) / ln(<k>)

    Parámetros
    ----------
    G : nx.Graph
        Grafo a analizar.
    name : str
        Nombre del modelo (para mensajes de log).

    Retorna
    -------
    dict con todas las métricas.
    """
    N = G.number_of_nodes()
    E = G.number_of_edges()
    degrees = [d for _, d in G.degree()]
    avg_k = 2 * E / N if N > 0 else 0.0

    density = nx.density(G)
    avg_clustering = nx.average_clustering(G)

    if nx.is_connected(G):
        avg_path_length = nx.average_shortest_path_length(G)
        diameter = nx.diameter(G)
    else:
        avg_path_length = float("nan")
        diameter = float("nan")

    max_degree = max(degrees) if degrees else 0
    min_degree = min(degrees) if degrees else 0
    p95 = float(np.percentile(degrees, 95)) if degrees else 0.0
    n_hubs = sum(1 for d in degrees if d >= p95)

    gamma = _power_law_gamma(G)

    # Valores de referencia para red aleatoria equivalente
    c_random = avg_k / N if N > 0 else float("nan")
    l_random = math.log(N) / math.log(avg_k) if avg_k > 1 else float("nan")

    is_small_world = False
    if not math.isnan(avg_path_length) and not math.isnan(l_random):
        clustering_ratio = avg_clustering / c_random if c_random > 0 else 0
        path_ratio = avg_path_length / l_random if l_random > 0 else float("inf")
        # C >> C_random (ratio > 5) Y L ≈ L_random (ratio < 2)
        is_small_world = (clustering_ratio > 5) and (path_ratio < 2)

    return {
        "name": name,
        "n_nodes": N,
        "n_edges": E,
        "density": round(density, 6),
        "avg_clustering": round(avg_clustering, 4),
        "avg_path_length": round(avg_path_length, 4) if not math.isnan(avg_path_length) else float("nan"),
        "diameter": diameter,
        "avg_degree": round(avg_k, 3),
        "max_degree": max_degree,
        "min_degree": min_degree,
        "n_hubs": n_hubs,
        "power_law_gamma": round(gamma, 3) if not math.isnan(gamma) else float("nan"),
        "is_small_world": is_small_world,
        "c_random_ref": round(c_random, 6),
        "l_random_ref": round(l_random, 4) if not math.isnan(l_random) else float("nan"),
    }


def compare_models(graphs: dict) -> pd.DataFrame:
    """
    Calcula métricas para cada grafo del diccionario y retorna un DataFrame comparativo.

    Guarda el resultado en results/metrics_comparison.csv.

    Parámetros
    ----------
    graphs : dict
        Diccionario {"ER": G1, "WS": G2, "BA": G3} con los grafos a comparar.

    Retorna
    -------
    pd.DataFrame
        Tabla comparativa con una fila por modelo.
    """
    import os
    os.makedirs("results", exist_ok=True)

    rows = []
    for name, G in graphs.items():
        metrics = compute_all(G, name)
        rows.append(metrics)

    df = pd.DataFrame(rows).set_index("name")

    df.to_csv("results/metrics_comparison.csv")
    return df
