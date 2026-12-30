"""Passo 5: si scrive un reclamo in inglese e il programma indica l'ufficio o lo passa a un operatore."""

import joblib

from comune import FILE_MODELLO, SOGLIA, pulisci_testo


def classifica(modello, reclamo):
    """Restituisce gli uffici con la loro probabilita', dal piu' probabile."""
    probabilita = modello.predict_proba([pulisci_testo(reclamo)])[0]
    return sorted(zip(modello.classes_, probabilita), key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    modello = joblib.load(FILE_MODELLO)
    print("Scrivi un reclamo in inglese (Invio a vuoto per uscire).")
    while True:
        reclamo = input("\nReclamo: ").strip()
        if not reclamo:
            break
        risultati = classifica(modello, reclamo)
        ufficio, sicurezza = risultati[0]
        if sicurezza >= SOGLIA:
            print(f"Ufficio: {ufficio} (sicurezza {sicurezza:.0%})")
        else:
            print("Da verificare: passare a un operatore")
            print(f"Ufficio piu' probabile: {ufficio} (sicurezza {sicurezza:.0%})")
        print("Alternative: " + ", ".join(f"{u} {p:.0%}" for u, p in risultati[1:3]))
