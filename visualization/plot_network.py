"""
Visualización de snapshots de la red durante la simulación SIR.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np


# Paleta de colores por estado
COLOR_S = "#4A90D9"   # azul — susceptible
COLOR_I = "#E74C3C"   # rojo — infectado
COLOR_R = "#95A5A6"   # gris — recuperado
STATE_COLORS = {0: COLOR_S, 1: COLOR_I, 2: COLOR_R}


def _get_layout(G: nx.Graph) -> dict:
    """
    Calcula el layout del grafo según tamaño.
    N > 200 → Kamada-Kawai (preserva distancias globales)
    N ≤ 200 → Spring / Fruchterman-Reingold
    """
    N = G.number_of_nodes()
    if N > 200:
        pos = nx.kamada_kawai_layout(G)
    else:
        pos = nx.spring_layout(G, seed=42)
    return pos


def _state_at_step(sir_result: dict, t: int) -> dict:
    """
    Retorna el diccionario {nodo: estado} en el paso t.
    Los estados se reconstruyen a partir de infection_time.
    """
    infection_time = sir_result["infection_time"]
    series = sir_result["series"]
    T_max = len(series["S"]) - 1
    t = min(t, T_max)

    # Necesitamos saber cuántos R hay en el paso t para determinar quién se recuperó.
    # Como no guardamos recovery_time, usamos aproximación visual:
    # - Si nunca infectado → S
    # - Si infection_time <= t y t >= peak_time+10 → R (aproximación)
    # - Si infection_time <= t → I o R según posición en curva

    # Mejor reconstrucción: usar la serie como referencia de proporciones
    # y asignar estado usando infection_time + duración esperada.

    nodes = list(infection_time.keys())
    state_map = {}
    for v in nodes:
        it = infection_time[v]
        if it is None or it > t:
            state_map[v] = 0  # S
        else:
            state_map[v] = 1  # I (simplificación visual)

    # Ajustar para que los conteos de S e I sean consistentes con las series
    n_S_target = series["S"][t]
    n_R_target = series["R"][t]
    total = len(nodes)

    # Asignar R entre los nodos infectados más antiguos
    infected_nodes = sorted(
        [v for v in nodes if state_map[v] == 1],
        key=lambda v: infection_time[v],
    )
    n_to_recover = min(n_R_target, len(infected_nodes))
    for v in infected_nodes[:n_to_recover]:
        state_map[v] = 2  # R

    return state_map


def plot_snapshots(G: nx.Graph, sir_result: dict, name: str):
    """
    Genera 3 snapshots visuales del grafo durante la epidemia SIR.

    Momentos: t=0 (inicio), t=peak_time (pico de infectados), t=final.

    Codificación visual:
      Color: S=azul #4A90D9 | I=rojo #E74C3C | R=gris #95A5A6
      Tamaño de nodo: proporcional al grado (hubs más grandes).
      Layout: Kamada-Kawai si N>200, Spring si N≤200.

    Guarda imágenes en results/network_{name}_t{paso}.png a 150 dpi.

    Parámetros
    ----------
    G : nx.Graph
        Grafo de la simulación.
    sir_result : dict
        Resultado de models.sir.run().
    name : str
        Nombre del modelo ("ER", "WS", "BA").
    """
    os.makedirs("results", exist_ok=True)
    nodes = list(G.nodes())
    N = len(nodes)

    peak_time = sir_result["peak_time"]
    T_final = len(sir_result["series"]["S"]) - 1
    steps = [0, peak_time, T_final]
    labels = ["t=0 (inicio)", f"t={peak_time} (pico)", f"t={T_final} (final)"]

    pos = _get_layout(G)

    degrees = dict(G.degree())
    max_deg = max(degrees.values()) if degrees else 1
    node_sizes = {v: 20 + 200 * (degrees[v] / max_deg) for v in nodes}

    legend_patches = [
        mpatches.Patch(color=COLOR_S, label="Susceptible (S)"),
        mpatches.Patch(color=COLOR_I, label="Infectado (I)"),
        mpatches.Patch(color=COLOR_R, label="Recuperado (R)"),
    ]

    for t, label in zip(steps, labels):
        state_map = _state_at_step(sir_result, t)
        node_colors = [STATE_COLORS[state_map[v]] for v in nodes]
        sizes = [node_sizes[v] for v in nodes]

        fig, ax = plt.subplots(figsize=(8, 6))
        nx.draw_networkx(
            G,
            pos=pos,
            ax=ax,
            node_color=node_colors,
            node_size=sizes,
            edge_color="#CCCCCC",
            alpha=0.9,
            with_labels=False,
            width=0.3,
        )
        s_count = sir_result["series"]["S"][min(t, T_final)]
        i_count = sir_result["series"]["I"][min(t, T_final)]
        r_count = sir_result["series"]["R"][min(t, T_final)]
        ax.set_title(
            f"Red {name} — {label}\n"
            f"S={s_count}  I={i_count}  R={r_count}",
            fontsize=12,
        )
        ax.legend(handles=legend_patches, loc="upper right", fontsize=9)
        ax.axis("off")
        plt.tight_layout()

        fname = f"results/network_{name}_t{t}.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
