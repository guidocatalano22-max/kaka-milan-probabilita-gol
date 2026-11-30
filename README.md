# Kaká al Milan: probabilità di gol

Progetto Python per il corso Data Mining and Text Analytics del programma magistrale Intelligenza Artificiale, Impresa e Società presso IULM.

## Obiettivo

Stimare la probabilità che Kaká segni almeno un gol in una presenza ufficiale con il Milan. Confronto un perceptron e una piccola rete neurale MLP implementati con NumPy.

Ogni riga rappresenta una presenza, anche da subentrato. La risposta da prevedere è `segna`: 1 se il giocatore realizza almeno un gol, altrimenti 0. Considero l'intera partita, inclusi eventuali supplementari, mentre i tiri della serie finale di rigori sono esclusi. anche le gare senza una presenza del giocatore sono escluse. Una doppietta vale una sola risposta positiva.

Il codice è stato sviluppato con il supporto di strumenti di intelligenza artificiale e verificato attraverso esecuzioni e controlli dei risultati.

## Dati e fonti

Il dataset comprende 307 presenze, 104 gol e 81 presenze con almeno un gol; le presenze senza gol sono 226. Include le stagioni dal 2003/04 al 2008/09 e il ritorno nel 2013/14. Gli anni al Real Madrid sono esclusi.

- Archivio delle partite: [Maglia Rossonera](https://www.magliarossonera.it/statistiche/allMatchesForPlayer.php?pid=1005).
- Controllo dei totali: [Hall of Fame ufficiale AC Milan](https://www.acmilan.com/it/hall-of-fame/membri/ricardo-kaka).

La pagina HTML salvata è inclusa in `data/partite_kaka.html`, insieme al dataset derivato. Permette di ripetere la preparazione senza scaricare nuovamente il sito. La selezione della quinta tabella HTML dipende dalla struttura della pagina salvata; un futuro cambiamento del sito può richiedere un adattamento.

## Informazioni usate dal modello

| Colonna | Significato |
| --- | --- |
| `gol_precedenti_5` | Gol nelle precedenti cinque presenze della stagione, o nelle presenze disponibili se sono meno di cinque |
| `presenze_precedenti_5` | Numero di precedenti disponibili, da 0 a 5 |
| `giorni_dalla_presenza_precedente` | Giorni dalla precedente presenza con il Milan nella stessa stagione |
| `serie_a` | 1 per la Serie A, 0 altrimenti |
| `champions` | 1 per Champions League e preliminari, 0 altrimenti |
| `altre_coppe` | 1 per le altre competizioni, 0 altrimenti |

Gli storici ripartono da zero a ogni stagione. `shift(1)` esclude i gol della partita attuale dal calcolo del rendimento precedente. La distanza tra presenze non rappresenta necessariamente giorni di riposo: non comprende le eventuali gare con la nazionale. I gol e i minuti effettivi dell'incontro non vengono usati come ingressi.

## Organizzazione

| File o cartella | Funzione |
| --- | --- |
| `download_data.py` | Scarica e salva la pagina originale |
| `build_dataset.py` | Prepara e controlla il dataset e costruisce gli ingressi |
| `esplora_dati.py` | Produce riepiloghi e grafici descrittivi |
| `perceptron_classifier.py` | Implementa il perceptron |
| `mlp_classifier.py` | Implementa la MLP con sei ingressi, quattro neuroni nascosti e una uscita |
| `train_mlp.py` | Addestra, valuta, confronta e salva il modello |
| `predict.py` | Mostra una previsione storica per una data nel test |
| `requirements.txt` | Elenca le versioni delle librerie usate |
| `data/` | Contiene dati, grafici e confronto dei risultati |
| `docs/Resoconto_Kaka_Milan.pdf` | Spiega i passaggi essenziali e il codice per un'esposizione di circa 14 minuti |

## Come eseguire il progetto

Ambiente verificato: Python 3.13.9 su macOS, con le versioni indicate in `requirements.txt`. I comandi seguenti vanno eseguiti nel terminale, dalla cartella principale del progetto.

È possibile creare un ambiente dedicato su macOS o Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Installare le librerie:

```bash
python -m pip install -r requirements.txt
```

Usando la pagina HTML già inclusa, eseguire in ordine:

```bash
python build_dataset.py
python esplora_dati.py
python train_mlp.py
python predict.py
```

Gli script con i grafici possono attendere la chiusura delle finestre prima di restituire il controllo al terminale. I grafici vengono anche salvati nella cartella `data`.

`train_mlp.py` crea `data/modello_kaka.pkl`, che deve esistere prima di eseguire `predict.py`. Il modello salvato viene rigenerato localmente, anziché essere distribuito nel repository.

Per aggiornare anche la pagina originale, eseguire facoltativamente `python download_data.py` prima di `python build_dataset.py`; questo passaggio richiede una connessione Internet.

## Metodo

Le prime 245 presenze in ordine cronologico costituiscono l'allenamento; le ultime 62 costituiscono il test. L'allenamento termina il 29 ottobre 2008 e il test inizia il 2 novembre 2008.

La standardizzazione viene calcolata soltanto sull'allenamento e poi applicata anche al test. Il perceptron viene addestrato per 100 epoche con tasso di apprendimento 0,01. La MLP ha 33 parametri, ReLU nello strato nascosto e sigmoide in uscita; usa cross-entropy binaria, backpropagation, 1.000 epoche e tasso di apprendimento 0,05. Il seme casuale è 42.

La verifica è sequenziale: per una partita di test sono disponibili i risultati delle partite precedenti, già disputate, anche se appartengono allo stesso test. Modello e scaler restano fissi. Non è una previsione simultanea di tutte le partite future.

## Risultati sul test

Nel test ci sono 17 presenze con gol e 45 senza gol.

| Metodo | Accuratezza | Presenze con gol riconosciute su 17 | Falsi allarmi |
| --- | --- | --- | --- |
| Sempre non segna | 72,6% | 0 | 0 |
| Perceptron | 61,3% | 8 | 15 |
| MLP con soglia del 50% | 72,6% | 0 | 0 |

La MLP produce probabilità diverse, tutte inferiori al 50% nel test. Con questa soglia classifica quindi tutte le presenze come non segna. L'accuratezza del 72,6% non dimostra un miglioramento rispetto al riferimento.

Per valutare direttamente le probabilità confronto la MLP con la frequenza di presenze con gol nell'allenamento: 64 su 245, cioè il 26,1%. Il Brier score è la media degli errori quadratici tra probabilità e risposta reale; valori più bassi indicano un risultato migliore.

| Metodo | Brier score |
| --- | --- |
| Probabilità fissa del 26,1% | 0,19918 |
| MLP | 0,19940 |

Su questo test la MLP non migliora il riferimento neppure nella valutazione probabilistica. La perdita di allenamento scende da circa 0,72 a 0,564, ma questo adattamento non dimostra da solo una buona capacità di generalizzazione.

![Curva di apprendimento della MLP](data/curva_apprendimento_mlp.png)

## Esempi di previsione

Quando `predict.py` chiede la data, inserirla nel formato `AAAA-MM-GG`. Sono ammesse soltanto date corrispondenti a presenze nel test.

| Data da inserire | Partita | Probabilità stimata | Risultato reale |
| --- | --- | --- | --- |
| `2008-11-02` | Milan - Napoli | 29,0% | Non segna |
| `2014-01-06` | Milan - Atalanta | 22,5% | Segna |

Con la soglia del 50% la risposta è non segna in entrambi i casi: il primo esempio è classificato correttamente, il secondo no. I gol effettivi vengono letti soltanto per mostrare il confronto con la previsione.

## Conclusioni e limiti

Il progetto mostra un procedimento completo dalla raccolta dei dati alla previsione, con controlli sulla separazione temporale e una valutazione degli errori. Con questo dataset e queste impostazioni, la rete non supera il riferimento semplice.

I limiti principali sono il numero ridotto di esempi, l'uso di un solo giocatore, il cambiamento di contesto tra i due periodi al Milan e l'assenza di variabili su avversario, ruolo, titolarità e minuti attesi. Eventuali modifiche agli ingressi o ai parametri andrebbero scelte su un gruppo di validazione separato, mantenendo un test finale indipendente.
