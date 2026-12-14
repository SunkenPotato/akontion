import numpy as np

with np.load("data.npz") as data:
    X_full, y_full, seed = data["X"], data["y"], data["seed"]

rng = np.random.default_rng(seed=seed)
permutation = rng.permutation(len(X_full))

p80 = int(len(X_full[0]) * 0.8)
X_full, y_full = X_full[permutation], y_full[permutation]
X_train, y_train = X_full[:, p80:], y_full[:, p80:]
X_test, y_test = X_full[:, :p80], y_full[:, :p80]

class Model:
    def __init__(self, rng):
        self.layers = [Layer(2, 128, rng=rng), Layer(128, 128, rng=rng), Layer(128, 2, rng=rng, relu=False)]

    def __call__(self, X):
        last_output = X
        for layer in self.layers:
            last_output = layer.forward(last_output)
        return last_output

    def backward(self, d):
        last = d
        for layer in reversed(self.layers):
            last = layer.backward(last)
        return last

    def loss(self, X):
        logits = self(X)


class Layer:
    def __init__(self, n_in, n_out, relu=True, rng=np.random.default_rng()):
        self.weights = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))
        self.biases = np.zeros(n_out)
        self.relu = relu

    def forward(self, X):
        self.X = X
        z = X @ self.weights + self.biases
        if self.relu:
            self.mask = z > 0
            return z * self.mask
        return z

    def backward(self, d):
        if self.relu:
            d = d * self.mask

        self.dW = self.X.T @ d
        self.db = d.sum(axis=0)
        return d @ self.weights.T

model = Model(rng)