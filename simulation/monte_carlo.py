"""
Experimento Monte Carlo: múltiples réplicas SIR sobre los 3 modelos de red.
"""

import os

import numpy as np
import pandas as pd

from models.sir import run_batch, run


def run_experiment(graphs: dict, cfg) -> dict:
    """
    Experimento Monte Carlo SIR sobre múltiples topologías de red.

    Para cada red en `graphs`:
      1. N_SIMULATIONS réplicas de SIR con seed_mode="random"
      2. N_SIMULATIONS réplicas de SIR con seed_mode="hub"
      3. Calcula métricas agregadas: t_pico, final_size, R0_efectivo estimado
      4. Exporta resultados a results/monte_carlo_{nombre}.csv

    R0 efectivo empírico (aproximación):
      R0_eff ≈ final_size / (1 - final_size)  (solución implícita ecuación SIR)
      Nota: esto es una estimación, el R0 teórico = β / γ.

    Parámetros
    ----------
    graphs : dict
        {"ER": G1, "WS": G2, "BA": G3}
    cfg : module
        Módulo config.py con BETA, GAMMA, INITIAL_INFECTED, N_SIMULATIONS,
        MAX_STEPS, RANDOM_SEED.

    Retorna
    -------
    dict anidado:
      {nombre_red: {
          "random": batch_result_dict,
          "hub": batch_result_dict,
          "single_run": sir_result_dict,   ← una réplica completa para visualización
          "R0_eff_random": float,
          "R0_eff_hub": float,
      }}
    """
    os.makedirs("results", exist_ok=True)
    all_results = {}

    for name, G in graphs.items():
        print(f"    Red: {name}")
        results_net = {}

        for seed_mode in ("random", "hub"):
            batch = run_batch(
                G=G,
                beta=cfg.BETA,
                gamma=cfg.GAMMA,
                initial_infected=cfg.INITIAL_INFECTED,
                seed_mode=seed_mode,
                n_sims=cfg.N_SIMULATIONS,
                seed=cfg.RANDOM_SEED,
                max_steps=cfg.MAX_STEPS,
            )
            results_net[seed_mode] = batch

            # Exportar CSV de esta combinación
            T = len(batch["S_mean"])
            df = pd.DataFrame({
                "step": np.arange(T),
                "S_mean": batch["S_mean"],
                "S_std": batch["S_std"],
                "I_mean": batch["I_mean"],
                "I_std": batch["I_std"],
                "R_mean": batch["R_mean"],
                "R_std": batch["R_std"],
            })
            df.to_csv(f"results/monte_carlo_{name}_{seed_mode}.csv", index=False)

        # Réplica única para visualización de snapshots
        single = run(
            G=G,
            beta=cfg.BETA,
            gamma=cfg.GAMMA,
            initial_infected=cfg.INITIAL_INFECTED,
            seed_mode="random",
            seed=cfg.RANDOM_SEED,
            max_steps=cfg.MAX_STEPS,
        )
        results_net["single_run"] = single

        # R0 efectivo empírico
        for sm in ("random", "hub"):
            fs = results_net[sm]["final_size_mean"]
            r0_eff = fs / (1.0 - fs) if fs < 1.0 else float("inf")
            results_net[f"R0_eff_{sm}"] = round(r0_eff, 3)

        all_results[name] = results_net

    return all_results
