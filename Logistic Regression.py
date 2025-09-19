import numpy as np

# === Logistic Regression Scratch Class ===
class LogisticScratch:
    def __init__(self, lr=0.01, n_iter=10000, lam=0.0, batch_size=None, verbose=False):
        self.lr = lr; self.n_iter = n_iter; self.lam = lam
        self.batch_size = batch_size
        self.verbose = verbose
        self.w = None; self.b = 0
        self.loss_history = []

    def _sigmoid(self, z):
        out = np.empty_like(z)
        pos = z >= 0
        out[pos] = 1/(1+np.exp(-z[pos]))
        neg = ~pos
        exp_z = np.exp(z[neg])
        out[neg] = exp_z / (1+exp_z)
        return out

    def _loss(self, X, y):
        z = X.dot(self.w) + self.b
        abs_z = np.abs(z)
        loss = np.maximum(z, 0) - z*y + np.log1p(np.exp(-abs_z))
        return loss.mean() + 0.5*self.lam*np.dot(self.w, self.w)/X.shape[0]

    def fit(self, X, y):
        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0
        bs = self.batch_size or m

        for it in range(self.n_iter):
            perm = np.random.permutation(m)
            for start in range(0, m, bs):
                xb = X[perm[start:start+bs]]
                yb = y[perm[start:start+bs]]
                z = xb.dot(self.w) + self.b
                p = self._sigmoid(z)
                dw = xb.T.dot(p - yb) / xb.shape[0] + (self.lam/m)*self.w
                db = (p - yb).mean()
                self.w -= self.lr * dw
                self.b -= self.lr * db

            if it % 1000 == 0:  # check every 1000 iters
                loss = self._loss(X, y)
                self.loss_history.append(loss)
                if self.verbose:
                    print(f"iter {it}, loss {loss:.6f}")

    def predict_proba(self, X):
        return self._sigmoid(X.dot(self.w) + self.b)

    def predict(self, X, thresh=0.5):
        return (self.predict_proba(X) >= thresh).astype(int)


# === Sample Input (hours studied → pass/fail) ===
X = np.array([[1], [2], [3], [4], [5], [6]])  # hours studied
y = np.array([0, 0, 0, 1, 1, 1])              # 0=fail, 1=pass

# Train model
model = LogisticScratch(lr=0.1, n_iter=5000, verbose=True)
model.fit(X, y)

# Predictions
proba = model.predict_proba(X)
preds = model.predict(X)

print("\n--- Results ---")
print("Probabilities:", proba.round(3))
print("Predictions:", preds)
print("Final weights:", model.w)
print("Final bias:", model.b)
