from pathlib import Path
import pickle
import pandas as pd

cartella_progetto = Path(__file__).resolve().parent

file_modello = cartella_progetto / "data" / "modello_kaka.pkl"

with open(file_modello, "rb") as file:
    pacchetto = pickle.load(file)

modello = pacchetto["modello"]
scaler = pacchetto["scaler"]
colonne_ingresso = pacchetto["colonne_ingresso"]
inizio_test = pd.to_datetime(pacchetto["inizio_test"])

file_csv = cartella_progetto / "data" / "dataset.csv"
partite = pd.read_csv(file_csv, parse_dates=["data"])

partite_test = partite[partite["data"] >= inizio_test].copy()

print("Modello caricato correttamente.")
print("Partite disponibili:", len(partite_test))
print("Prima data disponibile:", partite_test["data"].min().date())
print("Ultima data disponibile:", partite_test["data"].max().date())
testo_data = input("\nInserisci la data della partita (AAAA-MM-GG): ")

data_scelta = pd.to_datetime(
    testo_data.strip(),
    format="%Y-%m-%d",
    errors="coerce"
)

if pd.isna(data_scelta):
    raise SystemExit("Data non valida. Usa il formato AAAA-MM-GG.")

partita = partite_test[partite_test["data"] == data_scelta]

if partita.empty:
    raise SystemExit("Questa data non corrisponde a una presenza nel test.")

ingressi = partita[colonne_ingresso].to_numpy(dtype=float)
ingressi = scaler.transform(ingressi)

probabilita = modello.predict_proba(ingressi)[0]

print("\nPartita:", partita["partita"].iloc[0])
print("Probabilità stimata di gol:", round(probabilita * 100, 1), "%")

previsione = "SEGNA" if probabilita >= 0.5 else "NON SEGNA"
print("Previsione con soglia del 50%:", previsione)

reale = "HA SEGNATO" if partita["segna"].iloc[0] == 1 else "NON HA SEGNATO"
print("Risultato effettivo:", reale)