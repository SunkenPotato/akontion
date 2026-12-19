import numpy as np
from torch import nn

class Standardizer:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    @classmethod
    def from_data(cls, data):
        return cls(np.nanmean(data, axis=0), np.nanstd(data, axis=0))

    def norm(self, data):
        return (data - self.mean) / self.std

    def revert(self, data):
        return self.std * data + self.mean


class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.trunk = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU()
        )

        self.regression = nn.Linear(64, 1)
        self.classifer = nn.Linear(64, 1)

    def forward(self, x):
        shared = self.trunk(x)

        return self.regression(shared).squeeze(-1), self.classifer(shared).squeeze(-1)
