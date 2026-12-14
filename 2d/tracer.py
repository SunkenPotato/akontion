# which goal do we have?
#
# we want to create a simple model capable of homing. what is homing?
# homing is the process when, given an original position (in our case of a 2D model, a 1D vector), and an offset, to find the angle

import math

N_PEAK = 1.3e12 # m^-3
H_PEAK = 250e3 # m (250km)
Q_E = 1.60217e-19 # coulomb
M_E = 9.10938e-31 # kg
EPS0 = 8.85418e-12 # ε_0
H_WIDTH = 0.5e5 # 50km
C_MU = (Q_E ** 2) / (4 * (math.pi ** 2) * EPS0 * M_E)
BEGIN_LAYER = H_PEAK - (H_WIDTH / 2)
F_CRITICAL = (1/(2 * math.pi)) * math.sqrt((N_PEAK * (Q_E ** 2)) / (EPS0 * M_E))

MIN_FREQ = 3000000  # 3MHz
MAX_FREQ = 30000000 # 30MHz

MIN_ELEVATION = 0
MAX_ELEVATION = math.pi / 2

def density(h: float):
    # chi is cancelled out since sec0 = 1
    z = (h - H_PEAK) / H_WIDTH
    return N_PEAK * math.exp(0.5 * (1 - z - math.exp(-z)))

def refractive_index_sq(f: float, h: float):
    return 1 - (density(h) * C_MU / (f ** 2))

def trace(elevation: float, freq: float, step: float = 100.0):
    if not MIN_ELEVATION < elevation < MAX_ELEVATION: raise ValueError("Elevation angle must be between 0 and pi/2")
    if not MIN_FREQ <= freq <= MAX_FREQ: raise ValueError("Frequency must be between 3 and 30MHz")

    if freq > F_CRITICAL / math.sin(elevation):
        return None

    x = 0
    y = 0
    mu_a = 1
    direction = 1
    while y >= 0:
        # sample middle of layer
        mu_b = refractive_index_sq(freq, y + (0.5 * step * direction))
        if mu_b < 0:
            return None
        mu_b = math.sqrt(mu_b)
        p = math.cos(elevation) * mu_a / mu_b
        if p >= 1:
            direction = -1
        else:
            elevation = math.acos(p)
            mu_a = mu_b
        slope = math.tan(elevation) * direction
        x += step / abs(slope)
        y += step * direction

    return x

