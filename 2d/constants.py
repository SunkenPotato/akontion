import math

import numpy as np

# Electron charge, C
Q_E = 1.602176634e-19
# Electron mass, kg
M_E = 9.1093837015e-31
# Constant of vacuum permittivity
EPS0 = 8.8541878128e-12

# Peak electron density in m^-3
N_E = 1.3e12
# Layer peak height
H_E = 250000
# Layer width
H_W = 50000

SEED = 42
RNG = np.random.default_rng(seed=SEED)

# Critical frequency
foF2 = math.sqrt(N_E * Q_E**2 / (EPS0 * M_E)) / (2 * math.pi)