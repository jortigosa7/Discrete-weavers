"""
Modelo Small World de Watts-Strogatz (1998).
"""

import networkx as nx


def generate(N: int, k: int, p_rewire: float, seed=None) -> nx.Graph:
    """
    Modelo Small World (Watts & Strogatz, 1998).

    Algoritmo:
      1. Anillo regular con N nodos, cada uno conectado a k vecinos más cercanos.
      2. Cada arista (u, v) se reconecta con probabilidad p_rewire a un nodo
         aleatorio w ≠ u y sin duplicar aristas.

    Propiedades según p_rewire:
      p = 0   → red regular (alto clustering, alta distancia)
      p ≈ 0.1 → small world (alto clustering, baja distancia) ← sweet spot
      p = 1   → red aleatoria (bajo clustering, baja distancia)

    Coeficiente de clustering en red regular: C ≈ 3(k-2) / (4(k-1))
    Longitud media de camino regular: L ≈ N / (2k)

    Si el grafo resultante no es conexo, retorna el componente gigante.

    Parámetros
    ----------
    N : int
        Número de nodos.
    k : int
        Número de vecinos en el anillo regular (debe ser par).
    p_rewire : float
        Probabilidad de reconexión de cada arista.
    seed : int | None
        Semilla para reproducibilidad.

    Retorna
    -------
    nx.Graph
        Grafo small world (o componente gigante).
    """
    rng_seed = int(seed) if seed is not None else None
    G = nx.watts_strogatz_graph(N, k, p_rewire, seed=rng_seed)

    if not nx.is_connected(G):
        componentes = sorted(nx.connected_components(G), key=len, reverse=True)
        print(
            f"  [AVISO] Watts-Strogatz no es conexo. "
            f"Componentes: {len(componentes)}. Usando componente gigante "
            f"({len(componentes[0])} nodos de {N})."
        )
        G = G.subgraph(componentes[0]).copy()

    return G
