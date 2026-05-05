"""
discrete_weavers — Simulador de difusión de ideas en redes sociales.

Ejecuta: python main.py
"""

import os
import sys
import time

# Forzar UTF-8 en stdout/stderr (necesario en Windows con cp1252)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Asegurar que los módulos del proyecto sean encontrables
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

import config as cfg
from networks import erdos_renyi, watts_strogatz, barabasi_albert
from metrics import compare_models
from simulation import run_experiment
from models import threshold
from visualization import (
    plot_snapshots,
    plot_sir_curves,
    plot_degree_distribution,
    plot_comparison_bars,
    plot_infection_heatmap,
    plot_cascade_comparison,
)


def phase(msg: str):
    """Registra el inicio de una fase y retorna el tiempo de inicio."""
    print(f"\n>> {msg}...", end=" ", flush=True)
    return time.perf_counter()


def ok(t0: float):
    """Registra el fin de una fase con tiempo transcurrido."""
    elapsed = time.perf_counter() - t0
    print(f"[OK] {elapsed:.1f}s")


def main():
    # ------------------------------------------------------------------ #
    # 0. Preparar directorio de resultados
    # ------------------------------------------------------------------ #
    os.makedirs("results", exist_ok=True)

    print("=" * 60)
    print("  discrete_weavers - Simulador de difusion en redes")
    print(f"  N={cfg.N}  beta={cfg.BETA}  gamma={cfg.GAMMA}  R0={cfg.BETA/cfg.GAMMA:.1f}")
    print("=" * 60)

    # ------------------------------------------------------------------ #
    # 1. Generar los 3 grafos
    # ------------------------------------------------------------------ #
    t0 = phase("Generando redes")
    rng = np.random.default_rng(cfg.RANDOM_SEED)

    G_er = erdos_renyi(cfg.N, cfg.P_ER, seed=cfg.RANDOM_SEED)
    G_ws = watts_strogatz(cfg.N, cfg.K_WS, cfg.P_REWIRE, seed=cfg.RANDOM_SEED)
    G_ba = barabasi_albert(cfg.N, cfg.M_BA, seed=cfg.RANDOM_SEED)

    graphs = {"ER": G_er, "WS": G_ws, "BA": G_ba}
    ok(t0)

    print(f"    ER: {G_er.number_of_nodes()} nodos, {G_er.number_of_edges()} aristas")
    print(f"    WS: {G_ws.number_of_nodes()} nodos, {G_ws.number_of_edges()} aristas")
    print(f"    BA: {G_ba.number_of_nodes()} nodos, {G_ba.number_of_edges()} aristas")

    # ------------------------------------------------------------------ #
    # 2. Métricas estructurales
    # ------------------------------------------------------------------ #
    t0 = phase("Calculando métricas de red")
    metrics_df = compare_models(graphs)
    ok(t0)

    print("\n  Tabla de métricas estructurales:")
    cols = ["n_nodes", "n_edges", "avg_degree", "avg_clustering",
            "avg_path_length", "diameter", "power_law_gamma", "is_small_world"]
    print(metrics_df[cols].to_string())

    # ------------------------------------------------------------------ #
    # 3. Monte Carlo SIR
    # ------------------------------------------------------------------ #
    t0 = phase(f"Ejecutando Monte Carlo SIR ({cfg.N_SIMULATIONS} réplicas × 3 redes × 2 semillas)")
    all_results = run_experiment(graphs, cfg)
    ok(t0)

    # ------------------------------------------------------------------ #
    # 4. Modelo de umbral de Watts
    # ------------------------------------------------------------------ #
    t0 = phase("Ejecutando modelo de umbral (Watts)")
    threshold_results = {}
    for name, G in graphs.items():
        res = threshold.run(
            G,
            threshold_dist=cfg.THRESHOLD_DIST,
            mu=cfg.THRESHOLD_MU,
            sigma=cfg.THRESHOLD_SIGMA,
            initial_active=cfg.INITIAL_INFECTED,
            seed=cfg.RANDOM_SEED,
        )
        threshold_results[name] = res
    ok(t0)

    print("\n  Resultados del modelo de umbral:")
    for name, res in threshold_results.items():
        flag = "GLOBAL" if res["is_global"] else "local"
        print(
            f"    {name}: cascada={res['cascade_size']:.3f} "
            f"({flag}), pasos={res['steps_to_convergence']}"
        )

    # ------------------------------------------------------------------ #
    # 5. Visualizaciones
    # ------------------------------------------------------------------ #
    t0 = phase("Generando visualizaciones")

    # 5a. Distribución de grado
    plot_degree_distribution(graphs)

    # 5b. Comparativa de métricas
    plot_comparison_bars(metrics_df)

    # 5c. Curvas SIR + snapshots + heatmap para cada red
    for name, G in graphs.items():
        single = all_results[name]["single_run"]
        batch_random = all_results[name]["random"]

        plot_sir_curves(batch_random, name, cfg.BETA, cfg.GAMMA)
        plot_snapshots(G, single, name)
        plot_infection_heatmap(G, single["infection_time"], name)

    # 5d. Comparativa de cascadas
    plot_cascade_comparison(all_results)

    ok(t0)

    # ------------------------------------------------------------------ #
    # 6. Resumen final
    # ------------------------------------------------------------------ #
    t0 = phase("Calculando resumen final")

    # ¿Qué red propaga más rápido? (menor t_pico medio)
    peak_times = {
        name: all_results[name]["random"]["peak_time_mean"]
        for name in graphs
    }
    fastest_net = min(peak_times, key=peak_times.get)

    # ¿Qué red infecta más? (mayor final_size)
    final_sizes = {
        name: all_results[name]["random"]["final_size_mean"]
        for name in graphs
    }
    most_infected = max(final_sizes, key=final_sizes.get)

    # Cambio de cascada hub vs random
    cascade_delta = {
        name: (
            all_results[name]["hub"]["final_size_mean"]
            - all_results[name]["random"]["final_size_mean"]
        )
        for name in graphs
    }

    # Umbral epidémico BA (Pastor-Satorras)
    ba_metrics = metrics_df.loc["BA"]
    avg_k_ba = ba_metrics["avg_degree"]
    # Para ley de potencia gamma in (2,3], <k^2>/<k> diverge => lambda_c -> 0
    gamma_ba = ba_metrics["power_law_gamma"]
    zero_threshold = gamma_ba < 3.0 if not np.isnan(gamma_ba) else True

    ok(t0)

    summary_lines = [
        "=" * 60,
        "  RESUMEN FINAL - discrete_weavers",
        "=" * 60,
        "",
        f"  N={cfg.N}  beta={cfg.BETA}  gamma={cfg.GAMMA}  R0_teorico={cfg.BETA/cfg.GAMMA:.1f}",
        "",
        "  PREGUNTA 1: ¿Qué red propaga más rápido? (menor t_pico)",
    ]
    for name in graphs:
        summary_lines.append(f"    {name}: t_pico = {peak_times[name]:.1f} pasos")
    summary_lines.append(f"  -> Respuesta: Red {fastest_net} (t_pico={peak_times[fastest_net]:.1f})")

    summary_lines += [
        "",
        "  PREGUNTA 2: ¿Qué red infecta más? (mayor final_size)",
    ]
    for name in graphs:
        summary_lines.append(f"    {name}: final_size = {final_sizes[name]:.3f}")
    summary_lines.append(f"  -> Respuesta: Red {most_infected} ({final_sizes[most_infected]:.3f})")

    summary_lines += [
        "",
        "  PREGUNTA 3: ¿Cuánto cambia la cascada semilla hub vs aleatoria?",
    ]
    for name in graphs:
        r = all_results[name]["random"]["final_size_mean"]
        h = all_results[name]["hub"]["final_size_mean"]
        pct = (h - r) / r * 100 if r > 0 else 0
        sign = "+" if pct >= 0 else ""
        summary_lines.append(
            f"    {name}: random={r:.3f} -> hub={h:.3f}  ({sign}{pct:.1f}%)"
        )

    summary_lines += [
        "",
        "  PREGUNTA 4: La red BA tiene umbral epidemico casi nulo?",
        f"    gamma_BA = {gamma_ba:.3f}  (gamma < 3 => <k^2> diverge => lambda_c -> 0)",
        f"    Condicion cumplida: {zero_threshold}",
        "    (Pastor-Satorras & Vespignani, 2001: redes SF con gamma<=3 carecen",
        "     de umbral epidemico finito en el limite N->inf)",
        "",
        "  ARCHIVOS GENERADOS en results/:",
        "    sir_curves_ER/WS/BA.png       — curvas S(t)I(t)R(t)",
        "    network_ER/WS/BA_t*.png       — snapshots de la red",
        "    heatmap_ER/WS/BA.png          — mapas de tiempo de infección",
        "    degree_distribution.png       — P(k) log-log",
        "    comparison_bars.png           — clustering y distancia por modelo",
        "    cascade_comparison.png        — cascada random vs hub",
        "    metrics_comparison.csv        — métricas estructurales",
        "    monte_carlo_{red}_{modo}.csv  — series SIR agregadas",
        "=" * 60,
    ]

    summary_text = "\n".join(summary_lines)
    print(summary_text)

    with open("results/summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text + "\n")

    print("\n  Resumen guardado en results/summary.txt")
    print("\n  Simulación completa.")


if __name__ == "__main__":
    main()
