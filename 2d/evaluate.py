import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

import constants
import gendata
from labels import labels
from model import Model, Standardizer

plotkind = sys.argv[1] if len(sys.argv) > 1 else None

ptest_start = int(gendata.SAMPLES * 0.9)
ptest_end = gendata.SAMPLES

torch.manual_seed(constants.SEED)

with np.load('data.npz') as data:
    X = data['X']
    t = data['t']
    reflected = data['reflected']

model_data = torch.load('model.pt')

xstd = Standardizer(model_data['x_mean'], model_data['x_std'])
yrstd = Standardizer(model_data['y_mean'], model_data['y_std'])

X_test, y_test_reg, y_test_cls = torch.from_numpy(xstd.norm(X[ptest_start:ptest_end, :])).float(), torch.from_numpy(yrstd.norm(t[ptest_start:ptest_end])).float(), torch.from_numpy(reflected[ptest_start:ptest_end]).float()
reflected_test = torch.from_numpy(reflected[ptest_start:ptest_end])
y_test_reg[torch.isnan(y_test_reg)] = 0.0

model = Model()
model.load_state_dict(model_data['model'])

error_reg = nn.MSELoss()
error_cls = nn.BCEWithLogitsLoss()

model.eval()

with torch.no_grad():
    test_y_hat_reg, test_y_hat_cls = model(X_test)
mask = reflected_test
loss_cls = error_cls(test_y_hat_cls, y_test_cls)
loss_reg = torch.tensor(0.0)
if mask.any():
    loss_reg = error_reg(test_y_hat_reg[mask], y_test_reg[mask])
total = 0.5 * (loss_reg + loss_cls)

print(f"Final total error: {total.item():.4f}\nClassifier error: {loss_cls}\nRegression error: {loss_reg}")

test_y_hat_reg, test_y_hat_cls = test_y_hat_reg.numpy(), test_y_hat_cls.numpy()
mask = mask.numpy()
elevation = X[ptest_start:ptest_end, 0][mask]
frequency = X[ptest_start:ptest_end, 1][mask]


y_hat_km = 0.001 * np.exp(yrstd.revert(test_y_hat_reg[mask])) * 2.0 / np.tan(elevation)
y_km = 0.001 * np.exp(t[ptest_start:ptest_end][mask]) * 2.0 / np.tan(elevation)
muf = constants.foF2 / np.sin(elevation)

km_err = np.abs(y_hat_km - y_km)
km_median_err = np.median(km_err)
km_max_err = np.max(km_err)
p_err = 100.0 * km_err / y_km
p95 = np.percentile(km_err, 95)
print(f"Median error: {km_median_err:.4f}km")
print(f"Error P95: {p95}; Maximum: {km_max_err:.4f}km")


def default():
    _fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))
    axs[0].plot([0, np.max(y_km)], [0, np.max(y_km)], c='green')
    axs[0].scatter(y_km, y_hat_km, s=5)
    axs[0].set_title(f"True vs. predicted values, median error: {km_median_err:.2f}km")
    axs[0].set_xlabel("True (integral, km)")
    axs[0].set_ylabel("Predicted (km)")
    axs[0].grid(True)

    axs[1].scatter(frequency / muf, p_err, s=5)
    axs[1].set_title("Error approaching MUF")
    axs[1].set_xlabel(r"$f / f_{MUF}$")
    axs[1].set_ylabel("Error, in %")
    axs[1].set_yscale('log')
    axs[1].grid(True)

def discrete_frequency_error_plots():
    freq = [5, 10, 15, 25]
    step = 0.5

    _fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(10, 4), sharex=True, sharey=True)

    def plot(frequency, plot):
        points = 1601
        f = np.full(shape=(points,), fill_value=frequency * 1e6)
        e = np.linspace(5, 85, points)
        e_rad = np.radians(e)
        _, _, _, t = labels(e_rad, f)
        y_hat_km = np.exp(
            yrstd.revert(
                model(
                    torch.from_numpy(xstd.norm(np.stack([e_rad, f], axis=1))).float()
                )[0].numpy())
        ) * 2.0 / np.tan(e_rad)

        y_km = np.exp(t) * 2.0 / np.tan(e_rad)
        error = np.abs(y_hat_km - y_km) / y_km

        plot.scatter(e, error, s=5)
        plot.set_title(f"Elevation vs. error (f={frequency}MHz)")
        plot.set_xlabel("Elevation (deg.)")
        plot.set_ylabel("Error, in %")
        plot.set_yscale('log')
        plot.grid(True)

    with torch.no_grad():
        model.eval()
        for i, freq in enumerate(freq):
            plot(freq, axs.flat[i])


if plotkind == 'default':
    default()
elif plotkind == 'df_plot':
    discrete_frequency_error_plots()
else:
    print("WARNING: no recognized plot kind / batch specified, using default...")
    default()

plt.show()