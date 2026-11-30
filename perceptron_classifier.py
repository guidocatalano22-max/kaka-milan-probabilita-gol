import numpy as np


class PerceptronClassifier:

    def __init__(self, tasso_apprendimento=0.01, epoche=100):
        self.tasso_apprendimento = tasso_apprendimento
        self.epoche = epoche

    def fit(self, X, y):
        self.pesi = np.zeros(X.shape[1])
        self.bias = 0.0

        for _ in range(self.epoche):
            for informazioni, risposta in zip(X, y):
                punteggio = np.dot(informazioni, self.pesi) + self.bias
                previsione = int(punteggio > 0)

                errore = risposta - previsione

                self.pesi += (
                    self.tasso_apprendimento * errore * informazioni
                )
                self.bias += self.tasso_apprendimento * errore

        return self

    def predict(self, X):
        punteggi = np.dot(X, self.pesi) + self.bias
        return (punteggi > 0).astype(int)