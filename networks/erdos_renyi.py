"""
Modelo de grafo aleatorio de Erdős-Rényi G(N, p).
"""

import networkx as nx


def generate(N: int, p: float, seed=None) -> nx.Graph:
    """
    Genera un grafo aleatorio G(N, p): cada par de nodos se enlaza con probabilidad p.

    Fórmula del grado esperado: <k> = p * (N - 1)
    Umbral de conectividad: p_c = ln(N) / N

    Si el grafo no es conexo, retorna el componente gigante (mayor componente
    conectada) e imprime un aviso.

    Parámetros
    ----------
    N : int
        Número de nodos.
    p : float
        Probabilidad de enlace entre cada par de nodos.
    seed : int | None
        Semilla para reproducibilidad.

    Retorna
    -------
    nx.Graph
        Grafo (o componente gigante si no es conexo).
    """
    rng_seed = int(seed) if seed is not None else None
    G = nx.erdos_renyi_graph(N, p, seed=rng_seed)

    if not nx.is_connected(G):
        componentes = sorted(nx.connected_components(G), key=len, reverse=True)
        print(
            f"  [AVISO] Erdős-Rényi no es conexo. "
            f"Componentes: {len(componentes)}. Usando componente gigante "
            f"({len(componentes[0])} nodos de {N})."
        )
        G = G.subgraph(componentes[0]).copy()

    return G
