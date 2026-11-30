from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

cartella_progetto = Path(__file__).resolve().parent
file_csv = cartella_progetto / "data" / "dataset.csv"

partite = pd.read_csv(file_csv)

senza_gol = (partite["segna"] == 0).sum()
con_gol = (partite["segna"] == 1).sum()

plt.bar(["Senza gol", "Almeno un gol"], [senza_gol, con_gol])
plt.ylabel("Numero di presenze")
plt.title("Kaká al Milan: presenze con e senza gol")
plt.tight_layout()

plt.savefig(cartella_progetto / "data" / "presenze_con_gol.png")
riepilogo = partite.groupby("stagione")["segna"].agg(["count", "sum"])
riepilogo.columns = ["presenze", "partite_con_gol"]

riepilogo["percentuale_con_gol"] = (
    riepilogo["partite_con_gol"] / riepilogo["presenze"] * 100
)

print("\nRendimento per stagione:")
print(riepilogo.round(1))

plt.figure()
plt.bar(riepilogo.index, riepilogo["percentuale_con_gol"])
plt.ylabel("Presenze con almeno un gol (%)")
plt.title("Kaká al Milan: frequenza di gol per stagione")
plt.xticks(rotation=45)
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(cartella_progetto / "data" / "gol_per_stagione.png")
plt.show()