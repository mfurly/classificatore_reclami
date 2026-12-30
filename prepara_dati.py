"""Passo 1: scarica i reclami, li pulisce e salva train.csv, validazione.csv e test.csv."""

import pandas as pd

from comune import FILE_TEST, FILE_TRAIN, FILE_VALIDAZIONE, PRODOTTO_UFFICIO, pulisci_testo

INDIRIZZO = "https://huggingface.co/datasets/milesbutler/consumer_complaints/resolve/main/data/"
RECLAMI_PER_UFFICIO = 3000
RECLAMI_VALIDAZIONE = 10000
SEME = 42  # rende il campione casuale sempre uguale


def pulisci_tabella(tabella):
    """Da una tabella grezza ricava due colonne: testo e ufficio."""
    pulita = pd.DataFrame({
        "testo": tabella["Consumer Complaint"].fillna("").map(pulisci_testo),
        "ufficio": tabella["Product"].map(PRODOTTO_UFFICIO),
    })
    pulita = pulita.dropna(subset=["ufficio"])      # prodotti fuori dai 7 uffici
    pulita = pulita[pulita["testo"] != ""]          # reclami senza testo
    return pulita.drop_duplicates(subset="testo")   # reclami ripetuti


def prepara(train_grezzo, test_grezzo):
    tutti = pulisci_tabella(train_grezzo)
    test = pulisci_tabella(test_grezzo)

    # Un reclamo gia' visto in addestramento non puo' stare nel test: sarebbe barare
    test = test[~test["testo"].isin(tutti["testo"])]

    # Addestramento: stesso numero di reclami per ogni ufficio.
    # Il test invece mantiene le proporzioni reali.
    train = tutti.groupby("ufficio").sample(n=RECLAMI_PER_UFFICIO, random_state=SEME)

    # Validazione: reclami scelti a caso tra quelli rimasti fuori dall'addestramento.
    # Serve a scegliere la soglia senza guardare il test.
    rimasti = tutti.drop(train.index)
    validazione = rimasti.sample(n=RECLAMI_VALIDAZIONE, random_state=SEME)
    return train, validazione, test


if __name__ == "__main__":
    print("Scarico i reclami (circa 170 MB, solo la prima volta)...")
    colonne = ["Consumer Complaint", "Product"]
    train_grezzo = pd.read_parquet(INDIRIZZO + "train-00000-of-00001.parquet", columns=colonne)
    test_grezzo = pd.read_parquet(INDIRIZZO + "test-00000-of-00001.parquet", columns=colonne)
    print(f"Reclami grezzi: {len(train_grezzo)} per l'addestramento, {len(test_grezzo)} per il test")

    train, validazione, test = prepara(train_grezzo, test_grezzo)

    FILE_TRAIN.parent.mkdir(exist_ok=True)
    train.to_csv(FILE_TRAIN, index=False)
    validazione.to_csv(FILE_VALIDAZIONE, index=False)
    test.to_csv(FILE_TEST, index=False)
    print(f"Reclami usati: {len(train)} per l'addestramento, "
          f"{len(validazione)} per la validazione, {len(test)} per il test")
    print("\nReclami di test per ufficio:")
    print(test["ufficio"].value_counts().to_string())
