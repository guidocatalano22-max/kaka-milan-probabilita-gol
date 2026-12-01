import pickle
import matplotlib.pyplot as plt
from mlp_classifier import MLPClassifier
from sklearn.metrics import confusion_matrix
from perceptron_classifier import PerceptronClassifier
import numpy as np
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler

cartella_progetto = Path(__file__).resolve().parent
file_csv = cartella_progetto / "data" / "dataset.csv"

partite = pd.read_csv(file_csv, parse_dates=["data"])
partite = partite.sort_values("data").reset_index(drop=True)

limite = int(len(partite) * 0.8)

allenamento = partite.iloc[:limite].copy()
test = partite.iloc[limite:].copy()

print("Presenze per allenamento:", len(allenamento))
print("Presenze per test:", len(test))

print("Ultima data di allenamento:", allenamento["data"].max().date())
print("Prima data di test:", test["data"].min().date())
colonne_ingresso = [
    "gol_precedenti_5",
    "presenze_precedenti_5",
    "giorni_dalla_presenza_precedente",
    "serie_a",
    "champions",
    "altre_coppe"
]

X_train = allenamento[colonne_ingresso].to_numpy(dtype=float)
y_train = allenamento["segna"].to_numpy(dtype=int)

X_test = test[colonne_ingresso].to_numpy(dtype=float)
y_test = test["segna"].to_numpy(dtype=int)

print("\nInformazioni per allenamento:", X_train.shape)
print("Risposte per allenamento:", y_train.shape)

print("Informazioni per test:", X_test.shape)
print("Risposte per test:", y_test.shape)
scaler = StandardScaler()

scaler.fit(X_train)

X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

print("\nMedie degli ingressi di allenamento:")
print(X_train.mean(axis=0).round(6))

print("\nDeviazioni standard degli ingressi di allenamento:")
print(X_train.std(axis=0).round(6))
previsioni_base = np.zeros(len(y_test), dtype=int)

risposte_corrette = (previsioni_base == y_test).sum()
accuratezza_base = risposte_corrette / len(y_test) * 100

print("\nRiferimento: rispondere sempre 'non segna'")
print("Risposte corrette:", risposte_corrette, "su", len(y_test))
print("Accuratezza:", round(accuratezza_base, 1), "%")
perceptron = PerceptronClassifier()

perceptron.fit(X_train, y_train)

previsioni_perceptron = perceptron.predict(X_test)

accuratezza_perceptron = (
    (previsioni_perceptron == y_test).mean() * 100
)

gol_riconosciuti = (
    (previsioni_perceptron == 1) & (y_test == 1)
).sum()

gol_reali = (y_test == 1).sum()

print("\nRisultati del perceptron:")
print("Accuratezza:", round(accuratezza_perceptron, 1), "%")
print("Partite con gol riconosciute:", gol_riconosciuti, "su", gol_reali)
matrice_perceptron = confusion_matrix(
    y_test,
    previsioni_perceptron,
    labels=[0, 1]
)

print("\nMatrice di confusione del perceptron:")
print(matrice_perceptron)
mlp = MLPClassifier()

print("\nAllenamento della rete MLP:")
mlp.fit(X_train, y_train)

probabilita_mlp = mlp.predict_proba(X_test)
previsioni_mlp = mlp.predict(X_test)

accuratezza_mlp = (previsioni_mlp == y_test).mean() * 100

matrice_mlp = confusion_matrix(
    y_test,
    previsioni_mlp,
    labels=[0, 1]
)

print("\nRisultati della rete MLP:")
print("Accuratezza:", round(accuratezza_mlp, 1), "%")
print("Matrice di confusione:")
print(matrice_mlp)

print("\nPrime cinque probabilità di gol:")
print(probabilita_mlp[:5].round(3))
probabilita_media = y_train.mean()

probabilita_base = np.full(len(y_test), probabilita_media)

brier_base = np.mean((probabilita_base - y_test) ** 2)
brier_mlp = np.mean((probabilita_mlp - y_test) ** 2)

print("\nConfronto delle probabilità:")
print("Probabilità fissa di riferimento:", round(probabilita_media * 100, 1), "%")
print("Errore Brier del riferimento:", round(brier_base, 4))
print("Errore Brier della MLP:", round(brier_mlp, 4))
plt.figure()

epoche = range(1, len(mlp.loss_history) + 1)
plt.plot(epoche, mlp.loss_history)

plt.xlabel("Epoca")
plt.ylabel("Errore di allenamento: cross-entropy")
plt.title("Apprendimento della rete MLP")
plt.tight_layout()

file_grafico = cartella_progetto / "data" / "curva_apprendimento_mlp.png"
plt.savefig(file_grafico)

print("\nCurva di apprendimento salvata in:", file_grafico)
pacchetto_modello = {
    "modello": mlp,
    "scaler": scaler,
    "colonne_ingresso": colonne_ingresso,
    "inizio_test": test["data"].min().strftime("%Y-%m-%d")
}

file_modello = cartella_progetto / "data" / "modello_kaka.pkl"

with open(file_modello, "wb") as file:
    pickle.dump(pacchetto_modello, file)

print("\nModello salvato in:", file_modello)
confronto = pd.DataFrame({
    "modello": [
        "Sempre non segna",
        "Perceptron",
        "MLP"
    ],
    "accuratezza_percentuale": [
        accuratezza_base,
        accuratezza_perceptron,
        accuratezza_mlp
    ],
    "gol_riconosciuti": [
        0,
        matrice_perceptron[1, 1],
        matrice_mlp[1, 1]
    ],
    "falsi_allarmi": [
        0,
        matrice_perceptron[0, 1],
        matrice_mlp[0, 1]
    ]
})

print("\nConfronto finale:")
print(confronto.round(1).to_string(index=False))

file_confronto = cartella_progetto / "data" / "confronto_modelli.csv"
confronto.to_csv(file_confronto, index=False, encoding="utf-8-sig")

print("\nConfronto salvato in:", file_confronto)

# Stessi dati di test per entrambi: righe reali, colonne previste.
figura, assi = plt.subplots(1, 2, figsize=(10, 4.5))

for asse, nome, matrice, accuratezza in zip(
    assi,
    ["Perceptron", "MLP (soglia 50%)"],
    [matrice_perceptron, matrice_mlp],
    [accuratezza_perceptron, accuratezza_mlp]
):
    asse.imshow(matrice, cmap="Reds", vmin=0, vmax=len(y_test))
    asse.set_xticks([0, 1], labels=["Non segna", "Segna"])
    asse.set_yticks([0, 1], labels=["Non segna", "Segna"])
    asse.set_xlabel("Previsione del modello")
    asse.set_ylabel("Risultato reale")
    asse.set_title(f"{nome}\nAccuratezza: {accuratezza:.1f}%")

    for riga in range(2):
        for colonna in range(2):
            valore = matrice[riga, colonna]
            colore = "white" if valore > len(y_test) / 2 else "black"
            asse.text(colonna, riga, str(valore), ha="center", va="center",
                      color=colore, fontsize=18)

figura.suptitle("Confronto sulle stesse 62 presenze di test")
figura.tight_layout()
file_grafico_confronto = cartella_progetto / "data" / "confronto_perceptron_mlp.png"
figura.savefig(file_grafico_confronto, dpi=180)
print("\nGrafico di confronto salvato in:", file_grafico_confronto)

plt.show()
