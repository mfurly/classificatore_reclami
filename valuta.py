"""Passo 4: misura il modello su reclami mai visti e lo confronta con le parole chiave."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score

from comune import CARTELLA_RISULTATI, FILE_MODELLO, FILE_TEST, SOGLIA, UFFICI
from parole_chiave import prevedi_con_parole_chiave
from scegli_soglia import prova_soglia


def coppie_confuse(veri, previsti, quante=5):
    """Gli errori piu' frequenti, in percentuale sui reclami dell'ufficio vero."""
    matrice = confusion_matrix(veri, previsti, labels=UFFICI, normalize="true")
    errori = [
        (matrice[i, j], vero, previsto)
        for i, vero in enumerate(UFFICI)
        for j, previsto in enumerate(UFFICI)
        if i != j
    ]
    return sorted(errori, reverse=True)[:quante]


def salva_matrice(veri, previsti, percorso):
    """Righe = ufficio vero, colonne = ufficio previsto. Ogni riga somma a 100%."""
    figura, assi = plt.subplots(figsize=(9, 7.5))
    ConfusionMatrixDisplay.from_predictions(
        veri, previsti, labels=UFFICI, normalize="true",
        values_format=".0%", cmap="Blues", colorbar=False, ax=assi,
    )
    assi.set_title("Dove finiscono i reclami di ogni ufficio")
    assi.set_xlabel("Ufficio previsto dal modello")
    assi.set_ylabel("Ufficio vero")
    plt.setp(assi.get_xticklabels(), rotation=35, ha="right")
    figura.tight_layout()
    figura.savefig(percorso, dpi=150)


if __name__ == "__main__":
    test = pd.read_csv(FILE_TEST)
    modello = joblib.load(FILE_MODELLO)
    veri = test["ufficio"]
    previsti = modello.predict(test["testo"])
    regola = test["testo"].map(prevedi_con_parole_chiave)

    righe = [
        f"Reclami di test: {len(test)}",
        f"F1 macro, parole chiave: {f1_score(veri, regola, average='macro'):.3f}",
        f"F1 macro, modello:       {f1_score(veri, previsti, average='macro'):.3f}",
        "",
        "Modello, ufficio per ufficio:",
        classification_report(veri, previsti, labels=UFFICI, digits=3),
        "Errori piu' frequenti:",
    ]
    for quota, vero, previsto in coppie_confuse(veri, previsti):
        righe.append(f"  {quota:.1%} dei reclami di '{vero}' finisce in '{previsto}'")
    all_operatore, giuste = prova_soglia(modello, test, SOGLIA)
    righe += [
        "",
        f"Con la soglia al {SOGLIA:.0%}:",
        f"  {all_operatore:.1%} dei reclami passa all'operatore",
        f"  {giuste:.1%} degli altri va all'ufficio giusto",
    ]
    testo = "\n".join(righe)
    print(testo)

    CARTELLA_RISULTATI.mkdir(exist_ok=True)
    (CARTELLA_RISULTATI / "valutazione.txt").write_text(testo + "\n", encoding="utf-8")
    salva_matrice(veri, previsti, CARTELLA_RISULTATI / "matrice_confusione.png")
    print("\nRisultati salvati nella cartella 'risultati'")
