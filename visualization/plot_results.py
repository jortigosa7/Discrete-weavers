"""
Visualizaciones de resultados de simulación: curvas SIR, distribuciones, comparativas.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
import pandas as pd
from scipy import stats


COLOR_S = "#4A90D9"
COLOR_I = "#E74C3C"
COLOR_R = "#95A5A6"
NET_COLORS = {"ER": "#E67E22", "WS": "#27AE60", "BA": "#8E44AD"}


def plot_sir_curves(results: dict, name: str, beta: float, gamma: float):
    """
    Curvas S(t), I(t), R(t) con banda ±1 desviación estándar en transparencia.

    Incluye:
      - Línea vertical punteada en t_pico (media).
      - Título con R0 teórico, β y γ.
      - Banda sombreada ±1σ para cada curva.

    Guarda en results/sir_curves_{name}.png

    Parámetros
    ----------
    results : dict
        Resultado de models.sir.run_batch() para el modo "random".
    name : str
        Nombre del modelo de red.
    beta, gamma : float
        Parámetros SIR para el título.
    """
    os.makedirs("results", exist_ok=True)
    T = len(results["S_mean"])
    t = np.arange(T)
    peak = results["peak_time_mean"]
    R0 = beta / gamma

    fig, ax = plt.subplots(figsize=(9, 5))

    for key, color, label in [
        ("S", COLOR_S, "Susceptibles S(t)"),
        ("I", COLOR_I, "Infectados I(t)"),
        ("R", COLOR_R, "Recuperados R(t)"),
    ]:
        mean = results[f"{key}_mean"]
        std = results[f"{key}_std"]
        ax.plot(t, mean, color=color, lw=2, label=label)
        ax.fill_between(t, mean - std, mean + std, color=color, alpha=0.15)

    ax.axvline(peak, color="black", ls="--", lw=1.2, label=f"Pico t={peak:.1f}")
    ax.set_xlabel("Tiempo (pasos)", fontsize=12)
    ax.set_ylabel("Número de nodos", fontsize=12)
    ax.set_title(
        f"Curvas SIR - Red {name}  |  R0={R0:.1f}  beta={beta}  gamma={gamma}",
        fontsize=13,
    )
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"results/sir_curves_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_degree_distribution(graphs: dict):
    """
    Distribución de grado en escala log-log para los 3 modelos de red.

    Para la red BA superpone el ajuste de ley de potencia P(k) ~ k^(-γ).
    Las 3 distribuciones se muestran en una sola figura con subplots.

    Guarda en results/degree_distribution.png

    Parámetros
    ----------
    graphs : dict
        {"ER": G1, "WS": G2, "BA": G3}
    """
    os.makedirs("results", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for ax, (name, G) in zip(axes, graphs.items()):
        degrees = [d for _, d in G.degree()]
        unique, counts = np.unique(degrees, return_counts=True)
        prob = counts / counts.sum()

        ax.scatter(unique, prob, color=NET_COLORS.get(name, "gray"),
                   s=25, alpha=0.8, label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")

        # Ajuste ley de potencia para BA
        if name == "BA" and len(unique) >= 3:
            mask = unique > 0
            log_k = np.log(unique[mask].astype(float))
            log_p = np.log(prob[mask])
            finite = np.isfinite(log_k) & np.isfinite(log_p)
            if finite.sum() >= 2:
                slope, intercept, *_ = stats.linregress(log_k[finite], log_p[finite])
                k_fit = np.linspace(unique.min(), unique.max(), 100)
                p_fit = np.exp(intercept + slope * np.log(k_fit))
                ax.plot(k_fit, p_fit, "k--", lw=1.5, label=f"gamma={-slope:.2f}")

        ax.set_xlabel("Grado k", fontsize=11)
        ax.set_ylabel("P(k)", fontsize=11)
        ax.set_title(f"Red {name}", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)

    plt.suptitle("Distribución de grado (log-log)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig("results/degree_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_bars(metrics_df: pd.DataFrame):
    """
    Gráfico de barras comparativo: clustering medio y distancia media por modelo.

    Incluye líneas horizontales de referencia correspondientes al grafo
    aleatorio equivalente (C_random y L_random).

    Guarda en results/comparison_bars.png

    Parámetros
    ----------
    metrics_df : pd.DataFrame
        DataFrame retornado por metrics.compare_models().
    """
    os.makedirs("results", exist_ok=True)
    names = list(metrics_df.index)
    colors = [NET_COLORS.get(n, "#7F8C8D") for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    # Clustering
    vals_c = metrics_df["avg_clustering"].values
    ax1.bar(names, vals_c, color=colors, alpha=0.8, edgecolor="white", lw=1.5)
    if "c_random_ref" in metrics_df.columns:
        ref_c = metrics_df["c_random_ref"].mean()
        ax1.axhline(ref_c, color="black", ls="--", lw=1.2,
                    label=f"C_random ≈ {ref_c:.4f}")
        ax1.legend(fontsize=9)
    ax1.set_title("Coeficiente de clustering medio", fontsize=12)
    ax1.set_ylabel("C", fontsize=11)
    ax1.grid(axis="y", alpha=0.3)

    # Distancia media
    vals_l = metrics_df["avg_path_length"].values
    ax2.bar(names, vals_l, color=colors, alpha=0.8, edgecolor="white", lw=1.5)
    if "l_random_ref" in metrics_df.columns:
        ref_l = metrics_df["l_random_ref"].dropna().mean()
        ax2.axhline(ref_l, color="black", ls="--", lw=1.2,
                    label=f"L_random ≈ {ref_l:.2f}")
        ax2.legend(fontsize=9)
    ax2.set_title("Distancia media (path length)", fontsize=12)
    ax2.set_ylabel("L", fontsize=11)
    ax2.grid(axis="y", alpha=0.3)

    plt.suptitle("Comparativa estructural de modelos de red", fontsize=13)
    plt.tight_layout()
    plt.savefig("results/comparison_bars.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_infection_heatmap(G: nx.Graph, infection_times: dict, name: str):
    """
    Mapa de calor de tiempos de infección sobre la red.

    Color de cada nodo: tiempo en que fue infectado.
    Nodos nunca infectados: blanco.
    Colormap: YlOrRd (amarillo → naranja → rojo = más rápido → más lento).

    Guarda en results/heatmap_{name}.png

    Parámetros
    ----------
    G : nx.Graph
        Grafo de la simulación.
    infection_times : dict
        {nodo: int | None} — tiempo de infección por nodo.
    name : str
        Nombre del modelo de red.
    """
    os.makedirs("results", exist_ok=True)
    nodes = list(G.nodes())
    N = len(nodes)

    times = [infection_times[v] for v in nodes]
    valid_times = [t for t in times if t is not None]
    t_max = max(valid_times) if valid_times else 1

    # Valores numéricos para el colormap (NaN para no infectados)
    color_vals = np.array(
        [float(t) if t is not None else float("nan") for t in times]
    )

    # Normalizar
    norm_vals = color_vals / t_max
    cmap = plt.cm.YlOrRd
    cmap.set_bad("white")  # no infectados en blanco

    node_colors = []
    for v in color_vals:
        if np.isnan(v):
            node_colors.append("white")
        else:
            node_colors.append(cmap(float(v) / t_max if t_max > 0 else 0))

    if N > 200:
        pos = nx.kamada_kawai_layout(G)
    else:
        pos = nx.spring_layout(G, seed=42)

    degrees = dict(G.degree())
    max_deg = max(degrees.values()) if degrees else 1
    node_sizes = [20 + 150 * (degrees[v] / max_deg) for v in nodes]

    fig, ax = plt.subplots(figsize=(8, 6))
    nx.draw_networkx(
        G,
        pos=pos,
        ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edge_color="#DDDDDD",
        with_labels=False,
        width=0.3,
        alpha=0.95,
    )

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=t_max))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("Tiempo de infección (pasos)", fontsize=10)

    infected_pct = 100 * len(valid_times) / N
    ax.set_title(
        f"Mapa de infección — Red {name}\n"
        f"{len(valid_times)}/{N} nodos infectados ({infected_pct:.1f}%)",
        fontsize=12,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"results/heatmap_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cascade_comparison(all_results: dict):
    """
    Barplot comparativo del tamaño final de cascada para los 3 modelos
    con las 2 estrategias de semilla (random y hub).

    Muestra el cambio relativo entre estrategias como anotación.

    Guarda en results/cascade_comparison.png

    Parámetros
    ----------
    all_results : dict
        Resultado de simulation.run_experiment().
    """
    os.makedirs("results", exist_ok=True)
    nets = list(all_results.keys())
    n = len(nets)

    x = np.arange(n)
    width = 0.35

    random_fs = [all_results[net]["random"]["final_size_mean"] for net in nets]
    hub_fs = [all_results[net]["hub"]["final_size_mean"] for net in nets]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars1 = ax.bar(x - width / 2, random_fs, width,
                   label="Semilla aleatoria", color="#3498DB", alpha=0.85)
    bars2 = ax.bar(x + width / 2, hub_fs, width,
                   label="Semilla hub", color="#E74C3C", alpha=0.85)

    # Anotar cambio relativo
    for i, (r, h) in enumerate(zip(random_fs, hub_fs)):
        if r > 0:
            delta = (h - r) / r * 100
            sign = "+" if delta >= 0 else ""
            ax.annotate(
                f"{sign}{delta:.1f}%",
                xy=(i, max(r, h) + 0.01),
                ha="center",
                fontsize=9,
                color="#2C3E50",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(nets, fontsize=12)
    ax.set_ylabel("Fracción final infectada", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_title("Tamaño de cascada: semilla aleatoria vs hub", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/cascade_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
