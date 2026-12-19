import numpy as np

import constants
import labels

MIN_ELEVATION = np.radians(5)
MAX_ELEVATION = np.radians(85)
MIN_FREQUENCY = 3000000
MAX_FREQUENCY = 30000000
SAMPLES = 50000

if __name__ == '__main__':
    elevation = constants.RNG.uniform(MIN_ELEVATION, MAX_ELEVATION, size=(SAMPLES,))
    frequency = constants.RNG.uniform(MIN_FREQUENCY, MAX_FREQUENCY, size=(SAMPLES,))

    reflection_mask, _h_r, _D, t = labels.labels(elevation, frequency)

    X = np.stack((elevation, frequency), axis=1)

    np.savez("data.npz", X=X, t=t, reflected=reflection_mask);
