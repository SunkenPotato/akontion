import numpy as np
import scipy as sc

import constants


def labels(elevation, frequency, fo=constants.foF2, h_e=constants.H_E, h_w=constants.H_W):
    # compute reflection condition (no sqrt needed since if x < 1 then x**2 < 1 and vice versa)
    # we use sin throughout the function because we're using elevation, not angle
    beta = (fo / (frequency * np.sin(elevation))) ** 2
    # reflection mask
    reflected = beta > 1

    # column versions of elevation, needed for gauss-legendre transform
    e_col = elevation[:, np.newaxis]
    f_col = frequency[:, np.newaxis]

    a = 1 + 2 * np.log(beta)
    z_r = a + sc.special.lambertw(-np.exp(-a), k=-1).real
    h_r = h_e + h_w * z_r

    x_j, w_j = np.polynomial.legendre.leggauss(400)
    S = np.sqrt(h_r[:, np.newaxis])
    s = 0.5 * S * (x_j + 1)
    wprime = 0.5 * S * w_j
    h = h_r[:, np.newaxis] - s**2
    z = (h - h_e)/h_w
    C = np.exp(0.5 * (1 - z - np.exp(-z)))
    mu_squared = 1 - (fo / f_col)**2 * C
    g = (2 * s * np.cos(e_col)) / np.sqrt(mu_squared - np.cos(e_col) ** 2)
    D = 2 * np.sum(wprime * g, axis=1)
    hprime = 0.5 * D * np.tan(elevation)
    t = np.log(hprime)

    t[~reflected] = float('nan')
    h_r[~reflected] = float('nan')
    D[~reflected] = float('nan')

    return reflected, h_r, D, t