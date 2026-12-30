"""Passo 3: prova diverse soglie di sicurezza sui reclami di validazione."""

import joblib
import pandas as pd

from comune import CARTELLA_RISULTATI, FILE_MODELLO, FILE_VALIDAZIONE

SOGLIE = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def prova_soglia(modello, reclami, soglia):
    """Restituisce la quota passata all'operatore e la quota di risposte giuste sul resto."""
    # Per ogni reclamo, la sicurezza e' la probabilita' dell'ufficio piu' probabile
    sicurezza = modello.predict_proba(reclami["testo"]).max(axis=1)
    decisi = sicurezza >= soglia
    giusti = modello.predict(reclami["testo"]) == reclami["ufficio"]
    return 1 - decisi.mean(), giusti[decisi].mean()


if __name__ == "__main__":
    modello = joblib.load(FILE_MODELLO)
    validazione = pd.read_csv(FILE_VALIDAZIONE)

    righe = [f"Reclami di validazione: {len(validazione)}", "Soglia   All'operatore   Risposte giuste sugli altri"]
    for soglia in SOGLIE:
        all_operatore, giuste = prova_soglia(modello, validazione, soglia)
        righe.append(f"{soglia:>6.0%}   {all_operatore:>13.1%}   {giuste:>27.1%}")
    testo = "\n".join(righe)
    print(testo)

    CARTELLA_RISULTATI.mkdir(exist_ok=True)
    (CARTELLA_RISULTATI / "soglie.txt").write_text(testo + "\n", encoding="utf-8")
