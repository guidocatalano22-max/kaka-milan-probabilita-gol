import requests
from pathlib import Path
url = "https://www.magliarossonera.it/statistiche/allMatchesForPlayer.php?pid=1005"

risposta = requests.get(url, timeout=30)

print("Codice della risposta:", risposta.status_code)

risposta.raise_for_status()

print("Caratteri ricevuti:", len(risposta.text))
cartella_progetto = Path(__file__).resolve().parent
cartella_dati = cartella_progetto / "data"
cartella_dati.mkdir(exist_ok=True)

file_html = cartella_dati / "partite_kaka.html"
file_html.write_bytes(risposta.content)

print("Pagina salvata in:", file_html)
print(
    "Nome del giocatore presente:",
    "RICARDO" in risposta.text.upper() and "KAK" in risposta.text.upper()
)