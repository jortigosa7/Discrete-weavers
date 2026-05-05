# discrete_weavers

Simulador de difusión de ideas en redes sociales usando modelos de grafos y epidemiología computacional.

## Descripción

Implementa dos modelos de difusión sobre tres topologías de red distintas:

| Módulo | Descripción |
|--------|-------------|
| `networks/erdos_renyi.py` | Grafo aleatorio G(N,p) — Erdős & Rényi (1959) |
| `networks/watts_strogatz.py` | Red small-world — Watts & Strogatz (1998) |
| `networks/barabasi_albert.py` | Red libre de escala — Barabási & Albert (1999) |
| `models/sir.py` | Modelo SIR estocástico discreto con 3 estrategias de semilla |
| `models/threshold.py` | Modelo de umbral de Watts (2002) — difusión binaria |
| `metrics/graph_metrics.py` | Métricas estructurales: clustering, path length, γ, small-world |
| `simulation/monte_carlo.py` | Experimento Monte Carlo: N réplicas SIR por red y semilla |
| `visualization/plot_network.py` | Snapshots temporales de la red coloreados por estado SIR |
| `visualization/plot_results.py` | Curvas SIR, distribuciones de grado, heatmaps, comparativas |

## Instalación

```bash
# Crear entorno virtual (opcional pero recomendado)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# Instalar dependencias
pip install -r requirements.txt
```

## Uso

```bash
cd discrete_weavers
python main.py
```

Todos los resultados (PNG, CSV, TXT) se guardan en `results/`.

## Parámetros principales (`config.py`)

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `N` | 500 | Número de nodos |
| `BETA` | 0.3 | Tasa de transmisión SIR |
| `GAMMA` | 0.05 | Tasa de recuperación SIR |
| `N_SIMULATIONS` | 100 | Réplicas Monte Carlo |
| `SEED_MODE` | "random" | Estrategia de semilla |
| `RANDOM_SEED` | 42 | Semilla global |

R₀ teórico = β/γ = **6.0**

## Modelos de red

### Erdős-Rényi G(N, p)
- Grado esperado: `<k> = p(N-1)`
- Umbral de conectividad: `p_c = ln(N)/N`
- Distribución de grado: Poisson (homogénea)

### Watts-Strogatz (Small World)
- p≈0 → red regular, p≈1 → red aleatoria, p≈0.1 → **sweet spot**
- Alto clustering + baja distancia media

### Barabási-Albert (Libre de escala)
- P(k) ~ k^(-γ), γ ≈ 3
- Umbral epidémico λ_c → 0 cuando N → ∞ (Pastor-Satorras, 2001)

## Archivos generados

```
results/
├── summary.txt                     ← resumen con preguntas respondidas
├── metrics_comparison.csv          ← tabla estructural de las 3 redes
├── sir_curves_{ER,WS,BA}.png       ← curvas S(t) I(t) R(t) con ±1σ
├── network_{ER,WS,BA}_t{0,pico,final}.png  ← snapshots SIR
├── heatmap_{ER,WS,BA}.png          ← tiempo de infección por nodo
├── degree_distribution.png         ← P(k) log-log + ajuste BA
├── comparison_bars.png             ← clustering y distancia por modelo
├── cascade_comparison.png          ← tamaño cascada random vs hub
└── monte_carlo_{red}_{modo}.csv    ← series temporales agregadas
```

## Referencias

- Erdős, P. & Rényi, A. (1959). *On random graphs*. Publicationes Mathematicae.
- Watts, D.J. & Strogatz, S.H. (1998). *Collective dynamics of small-world networks*. Nature.
- Barabási, A.L. & Albert, R. (1999). *Emergence of scaling in random networks*. Science.
- Pastor-Satorras, R. & Vespignani, A. (2001). *Epidemic spreading in scale-free networks*. PRL.
- Watts, D.J. (2002). *A simple model of global cascades on random networks*. PNAS.
