from pathlib import Path
import pandas as pd

cartella_progetto = Path(__file__).resolve().parent
file_html = cartella_progetto / "data" / "partite_kaka.html"

tabelle = pd.read_html(file_html)

print("Numero di tabelle trovate:", len(tabelle))

for numero, tabella in enumerate(tabelle):
    print("Tabella", numero, "- righe:", len(tabella))
partite = tabelle[4][["DATA", "PARTITA", "PARTITA.2", "MIN", "GF"]].copy()

partite.columns = ["data", "competizione", "partita", "minuti", "gol"]

print("\nPrime cinque partite:")
print(partite.head().to_string(index=False))

print("\nPresenze:", len(partite))
print("Gol totali:", partite["gol"].sum())
partite["data"] = pd.to_datetime(partite["data"], format="%d/%m/%Y")

partite = partite.sort_values("data").reset_index(drop=True)

print("\nPrime tre presenze in ordine cronologico:")
print(partite.head(3).to_string(index=False))

print("\nUltime tre presenze:")
print(partite.tail(3).to_string(index=False))
partite["stagione"] = partite["competizione"].str.extract(
    r"(\d{4}-\d{4})",
    expand=False
)

print("\nPresenze per stagione:")
print(partite.groupby("stagione").size())
partite["segna"] = (partite["gol"] > 0).astype(int)

print("\nPartite senza gol:", (partite["segna"] == 0).sum())
print("Partite con almeno un gol:", (partite["segna"] == 1).sum())
print("Totale presenze:", len(partite))
partite["competizione"] = partite["competizione"].str.replace(
    r"\s+\d{4}-\d{4}.*$",
    "",
    regex=True
).str.strip()

print("\nPresenze per competizione:")
print(partite["competizione"].value_counts())
print("\nValori mancanti per colonna:")
print(partite.isna().sum())

duplicati = partite.duplicated(subset=["data", "partita"]).sum()

print("\nPartite duplicate:", duplicati)
partite["gol_precedenti_5"] = (
    partite.groupby("stagione")["gol"]
    .transform(
        lambda gol: gol.shift(1).rolling(window=5, min_periods=1).sum()
    )
    .fillna(0)
    .astype(int)
)

partite["presenze_precedenti_5"] = (
    partite.groupby("stagione").cumcount().clip(upper=5)
)

print("\nControllo del rendimento precedente:")
print(
    partite[
        ["data", "stagione", "gol", "gol_precedenti_5", "presenze_precedenti_5"]
    ].head(8).to_string(index=False)
)
prime_presenze = partite.groupby("stagione", sort=False).head(1)

print("\nControllo della prima presenza di ogni stagione:")
print(
    prime_presenze[
        ["data", "stagione", "gol_precedenti_5", "presenze_precedenti_5"]
    ].to_string(index=False)
)
partite["giorni_dalla_presenza_precedente"] = (
    partite.groupby("stagione")["data"]
    .diff()
    .dt.days
    .fillna(0)
    .astype(int)
)

print("\nControllo dei giorni tra le presenze:")
print(
    partite[
        ["data", "stagione", "giorni_dalla_presenza_precedente"]
    ].head(8).to_string(index=False)
)
partite["serie_a"] = (
    partite["competizione"] == "Serie A"
).astype(int)

partite["champions"] = (
    partite["competizione"].isin(
        ["Champions League", "Preliminari Champions League"]
    )
).astype(int)

partite["altre_coppe"] = (
    1 - partite["serie_a"] - partite["champions"]
)

colonne_competizione = ["serie_a", "champions", "altre_coppe"]

print("\nPresenze nei tre gruppi:")
print(partite[colonne_competizione].sum())
file_csv = cartella_progetto / "data" / "dataset.csv"

partite.to_csv(
    file_csv,
    index=False,
    encoding="utf-8-sig",
    date_format="%Y-%m-%d"
)

print("\nDataset salvato in:", file_csv)
print("Numero di righe:", len(partite))
print("Numero di colonne:", len(partite.columns))