"""
Modelo libre de escala de Barabási-Albert (1999).
"""

import networkx as nx


def generate(N: int, m: int, seed=None) -> nx.Graph:
    """
    Red libre de escala (Barabási-Albert, 1999).

    Mecanismo: crecimiento + apego preferencial.
      - Cada nuevo nodo se conecta a m nodos existentes.
      - La probabilidad de conectar al nodo i es proporcional a su grado:
          P(conectar a i) ∝ k_i

    Distribución de grado resultante (ley de potencia):
      P(k) ~ k^(-γ),  γ ≈ 3 para BA puro

    Propiedades:
      - Hubs de alto grado (heterogeneidad extrema)
      - Umbral epidémico λ_c → 0 cuando N → ∞ (Pastor-Satorras & Vespignani, 2001)
        porque <k²> / <k> diverge

    Parámetros
    ----------
    N : int
        Número final de nodos.
    m : int
        Número de aristas que añade cada nuevo nodo.
    seed : int | None
        Semilla para reproducibilidad.

    Retorna
    -------
    nx.Graph
        Red libre de escala (siempre conexa por construcción).
    """
    rng_seed = int(seed) if seed is not None else None
    G = nx.barabasi_albert_graph(N, m, seed=rng_seed)

    # BA es conexo por construcción, pero verificamos por robustez
    if not nx.is_connected(G):
        componentes = sorted(nx.connected_components(G), key=len, reverse=True)
        print(
            f"  [AVISO] Barabási-Albert no es conexo (inesperado). "
            f"Usando componente gigante ({len(componentes[0])} nodos de {N})."
        )
        G = G.subgraph(componentes[0]).copy()

    return G
