import copy
import sys

import numpy as np
import torch
from torch import nn

import constants
import gendata
from model import Model, Standardizer

torch.manual_seed(constants.SEED)

WEIGHTS_FILE_OUT = sys.argv[1] if len(sys.argv) > 1 else None

with np.load('data.npz') as data:
    X = data['X']
    t = data['t']
    reflected = data['reflected']

ptrain = int(gendata.SAMPLES * 0.8)
pvalid = int(gendata.SAMPLES * 0.9)
ptest = gendata.SAMPLES

X_train, y_train_reg, y_train_cls = X[:ptrain, :], t[:ptrain], reflected[:ptrain]
X_valid, y_valid_reg, y_valid_cls = X[ptrain:pvalid, :], t[ptrain:pvalid], reflected[ptrain:pvalid]
reflected_train, reflected_valid, reflected_test = torch.from_numpy(reflected[:ptrain]), torch.from_numpy(reflected[ptrain:pvalid]), torch.from_numpy(reflected[pvalid:ptest])

xstd = Standardizer.from_data(X_train)
yrstd = Standardizer.from_data(y_train_reg)

X_train = torch.from_numpy(xstd.norm(X_train)).float()
X_valid = torch.from_numpy(xstd.norm(X_valid)).float()
y_train_reg, y_valid_reg = torch.from_numpy(yrstd.norm(y_train_reg)).float(), torch.from_numpy(yrstd.norm(y_valid_reg)).float()
y_train_cls, y_valid_cls = torch.from_numpy(y_train_cls).float(), torch.from_numpy(y_valid_cls).float()

y_train_reg[torch.isnan(y_train_reg)], y_valid_reg[torch.isnan(y_valid_reg)] = 0.0, 0.0

model = Model()
error_reg = nn.MSELoss()
error_cls = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

EPOCHS = 500
BATCH_SIZE = 256
BATCHES = int(np.ceil(ptrain / BATCH_SIZE))

print("Beginning training...")
best_params, best_total = None, None

for epoch in range(EPOCHS):
    perm = torch.randperm(ptrain)

    for batch in range(BATCHES):
        idx = perm[batch * BATCH_SIZE:(batch + 1) * BATCH_SIZE]
        y_hat_reg, y_hat_cls = model(X_train[idx])
        mask = reflected_train[idx]

        loss_cls = error_cls(y_hat_cls, y_train_cls[idx])
        loss_reg = torch.tensor(0.0)
        if mask.any():
            loss_reg = error_reg(y_hat_reg[mask], y_train_reg[idx][mask])

        total = 0.5 * (loss_reg + loss_cls)

        optimizer.zero_grad()
        total.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        valid_y_hat_reg, valid_y_hat_cls = model(X_valid)
        mask = reflected_valid

        loss_cls = error_cls(valid_y_hat_cls, y_valid_cls)
        loss_reg = torch.tensor(0.0)
        if mask.any():
            loss_reg = error_reg(valid_y_hat_reg[mask], y_valid_reg[mask])

        total = 0.5 * (loss_reg + loss_cls)
        print(f"Epoch {epoch+1}/{EPOCHS}\nClassifier error: {loss_cls.item():.4f}, regression error: {loss_reg}")

        if best_total is None or total < best_total:
            best_total = total
            best_params = copy.deepcopy(model.state_dict())

    model.train()

if WEIGHTS_FILE_OUT is not None:
    print(f"Saving weights and standardizers to {WEIGHTS_FILE_OUT}")
    torch.save({
        "x_std": xstd.std.tolist(), "x_mean": xstd.mean.tolist(),
        "y_std": yrstd.std.tolist(), "y_mean": yrstd.mean.tolist(),
        "model": best_params
    }, WEIGHTS_FILE_OUT)