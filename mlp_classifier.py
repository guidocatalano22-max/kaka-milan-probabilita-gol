import numpy as np


class MLPClassifier:

    def __init__(self, tasso_apprendimento=0.05, epoche=1000):
        self.tasso_apprendimento = tasso_apprendimento
        self.epoche = epoche

        generatore = np.random.default_rng(42)

        self.W1 = generatore.normal(0, 0.5, (6, 4))
        self.b1 = np.zeros(4)

        self.W2 = generatore.normal(0, 0.5, (4, 1))
        self.b2 = np.zeros(1)

        self.loss_history = []

    def _forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)

        punteggio = self.a1 @ self.W2 + self.b2
        punteggio = np.clip(punteggio, -50, 50)

        return 1 / (1 + np.exp(-punteggio))

    def predict_proba(self, X):
        return self._forward(X).ravel()

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def fit(self, X, y):
        y = y.reshape(-1, 1)
        n_partite = len(X)
        self.loss_history = []

        for epoca in range(self.epoche):
            probabilita = self._forward(X)

            p = np.clip(probabilita, 0.0000001, 0.9999999)
            errore_medio = -np.mean(
                y * np.log(p) + (1 - y) * np.log(1 - p)
            )
            self.loss_history.append(float(errore_medio))

            d_z2 = (probabilita - y) / n_partite
            d_W2 = self.a1.T @ d_z2
            d_b2 = d_z2.sum(axis=0)

            d_z1 = (d_z2 @ self.W2.T) * (self.z1 > 0)
            d_W1 = X.T @ d_z1
            d_b1 = d_z1.sum(axis=0)

            self.W1 -= self.tasso_apprendimento * d_W1
            self.b1 -= self.tasso_apprendimento * d_b1
            self.W2 -= self.tasso_apprendimento * d_W2
            self.b2 -= self.tasso_apprendimento * d_b2

            if (epoca + 1) % 200 == 0:
                print(
                    "Epoca:", epoca + 1,
                    "- errore medio:", round(float(errore_medio), 4)
                )

        return self