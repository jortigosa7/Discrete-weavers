# === PARÁMETROS DE RED ===
N = 500

# Erdős-Rényi
P_ER = 0.01

# Watts-Strogatz
K_WS = 6
P_REWIRE = 0.1

# Barabási-Albert
M_BA = 3

# === PARÁMETROS SIR ===
BETA = 0.3        # tasa de transmisión
GAMMA = 0.05      # tasa de recuperación
# R0 = BETA / GAMMA = 6.0

# === PARÁMETROS DE SIMULACIÓN ===
INITIAL_INFECTED = 5
N_SIMULATIONS = 100
MAX_STEPS = 200
SEED_MODE = "random"   # "random" | "hub" | "bridge"
RANDOM_SEED = 42

# === MODELO DE UMBRAL ===
THRESHOLD_DIST = "uniform"
THRESHOLD_MU = 0.3
THRESHOLD_SIGMA = 0.1
