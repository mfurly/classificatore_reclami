# Classificatore di reclami bancari

Il programma legge il reclamo di un cliente, scritto in inglese, e indica a quale di 7 uffici della banca inviarlo.
Se la sicurezza è sotto il 50%, passa il reclamo a un operatore.
Usa TF-IDF per trasformare i testi in numeri e la regressione logistica per scegliere l'ufficio.

## Installazione

Serve [Anaconda](https://www.anaconda.com/download). Dal terminale (su Windows, "Anaconda Prompt"), dentro la cartella del progetto:

```bash
conda create -n reclami python=3.12
conda activate reclami
pip install -r requirements.txt
```

## Uso

`dati/` e `modello.joblib` sono già nello zip, quindi per la demo basta l'ultimo comando. Per rifare tutto da capo:

```bash
python prepara_dati.py   # scarica e pulisce i reclami (serve internet)
python addestra.py       # addestra il modello
python scegli_soglia.py  # confronta diverse soglie di sicurezza
python valuta.py         # misura i risultati
python demo.py           # prova con un reclamo scritto da te
```

## File

| File | Cosa fa |
|---|---|
| `comune.py` | Elenco degli uffici, soglia e pulizia del testo |
| `prepara_dati.py` | Scarica i reclami e prepara addestramento, validazione e test |
| `parole_chiave.py` | La regola semplice con cui confrontiamo il modello |
| `addestra.py` | Addestra il modello e lo salva |
| `scegli_soglia.py` | Prova diverse soglie di sicurezza sui reclami di validazione |
| `valuta.py` | Calcola F1 macro, matrice di confusione ed effetto della soglia |
| `demo.py` | Classifica un reclamo scritto nel terminale o lo passa a un operatore |

## Dati

Reclami pubblici inviati al CFPB, l'ente statunitense per la tutela dei consumatori finanziari, nella copia
[milesbutler/consumer_complaints](https://huggingface.co/datasets/milesbutler/consumer_complaints).
