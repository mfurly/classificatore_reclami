"""Cose usate da tutti gli altri file: percorsi, uffici e pulizia del testo."""

import re
from pathlib import Path

CARTELLA = Path(__file__).parent
FILE_TRAIN = CARTELLA / "dati" / "train.csv"
FILE_VALIDAZIONE = CARTELLA / "dati" / "validazione.csv"
FILE_TEST = CARTELLA / "dati" / "test.csv"
FILE_MODELLO = CARTELLA / "modello.joblib"
CARTELLA_RISULTATI = CARTELLA / "risultati"

# Se la sicurezza del modello e' sotto questa soglia, il reclamo passa a un operatore.
# Il valore e' stato scelto con scegli_soglia.py
SOGLIA = 0.50

# Ogni prodotto del dataset (a sinistra) viene assegnato a un nostro ufficio (a destra).
# I prodotti che non compaiono qui (trasferimenti di denaro, altri servizi) vengono esclusi.
PRODOTTO_UFFICIO = {
    "Credit reporting": "Segnalazioni creditizie",
    "Credit reporting, credit repair services, or other personal consumer reports": "Segnalazioni creditizie",
    "Debt collection": "Recupero crediti",
    "Mortgage": "Mutui",
    "Credit card": "Carte",
    "Credit card or prepaid card": "Carte",
    "Prepaid card": "Carte",
    "Checking or savings account": "Conti correnti e risparmio",
    "Bank account or service": "Conti correnti e risparmio",
    "Student loan": "Prestiti studenteschi",
    "Consumer Loan": "Altri prestiti",
    "Vehicle loan or lease": "Altri prestiti",
    "Payday loan": "Altri prestiti",
    "Payday loan, title loan, or personal loan": "Altri prestiti",
}

# I 7 uffici, senza ripetizioni e sempre nello stesso ordine
UFFICI = list(dict.fromkeys(PRODOTTO_UFFICIO.values()))


def pulisci_testo(testo):
    """Tiene solo le parole: minuscole, senza numeri, punteggiatura e dati oscurati."""
    testo = testo.lower()
    testo = re.sub(r"x{2,}", " ", testo)       # XXXX = dati personali oscurati
    testo = re.sub(r"[^a-z]+", " ", testo)     # tutto cio' che non e' una lettera
    return testo.strip()
