"""Passo 2: addestra il modello sui reclami di train.csv e lo salva."""

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from comune import FILE_MODELLO, FILE_TRAIN


def crea_modello():
    return make_pipeline(
        # Trasforma ogni testo in numeri: un peso per ogni parola o coppia di parole
        TfidfVectorizer(
            stop_words="english",   # ignora parole vuote come "the" e "and"
            ngram_range=(1, 2),     # usa parole singole e coppie ("credit card")
            min_df=5,               # ignora cio' che compare in meno di 5 reclami
        ),
        # Impara quanto ogni parola spinge verso ciascun ufficio
        LogisticRegression(max_iter=1000),
    )


if __name__ == "__main__":
    train = pd.read_csv(FILE_TRAIN)
    print(f"Addestro il modello su {len(train)} reclami...")
    modello = crea_modello()
    modello.fit(train["testo"], train["ufficio"])
    joblib.dump(modello, FILE_MODELLO)
    print(f"Parole e coppie di parole usate: {len(modello[0].vocabulary_)}")
    print(f"Modello salvato in {FILE_MODELLO.name}")
