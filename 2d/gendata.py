import numpy as np

import tracer

# GOAL: Construct data for a model to perform homing, i.e.:
#
# Given a target vector X and frequency f, which angle does a beam need to be fired at to reach the vector X?
#
# The model will be a multi-task model with the inputs X and f, the output theta in radians,
# and whether or not the ray reaches the ground.
#
# 25k samples.

SAMPLES = 25000
SEED = 42

X = np.zeros(shape=(SAMPLES, 2))
y = np.zeros(shape=(SAMPLES, 2))
rng = np.random.default_rng(SEED)

for i in range(SAMPLES):
    elevation = rng.uniform(tracer.MIN_ELEVATION, tracer.MAX_ELEVATION)
    freq = rng.uniform(tracer.MIN_FREQ, tracer.MAX_FREQ)
    dx = tracer.trace(elevation, freq)
    out = 0 if dx is None else dx
    reflects = 0 if dx is None else 1

    X[i, 0], X[i, 1] = elevation, freq
    y[i, 0], y[i, 1] = out, reflects

    if i % 1000 == 0: print(f"{i}/{SAMPLES}")

print("Sample generation complete, normalizing...")

np.savez("data.npz", X=X, y=y, seed=SEED)