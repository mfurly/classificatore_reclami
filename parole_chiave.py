"""Il termine di paragone: una regola banale che conta le parole chiave."""

PAROLE_CHIAVE = {
    "Segnalazioni creditizie": ["credit report", "equifax", "experian", "transunion", "inquiry"],
    "Recupero crediti": ["debt", "collection", "collector", "owe"],
    "Mutui": ["mortgage", "escrow", "foreclosure", "refinance", "home loan"],
    "Carte": ["credit card", "prepaid card", "card"],
    "Conti correnti e risparmio": ["checking", "savings", "overdraft", "deposit", "branch"],
    "Prestiti studenteschi": ["student loan", "navient", "school", "forbearance"],
    "Altri prestiti": ["payday", "personal loan", "auto loan", "car", "vehicle"],
}


def prevedi_con_parole_chiave(testo):
    """Sceglie l'ufficio con piu' parole chiave nel testo (gia' pulito)."""
    testo = f" {testo} "  # gli spazi evitano di trovare "car" dentro "card"
    punteggi = {
        ufficio: sum(testo.count(f" {parola} ") for parola in parole)
        for ufficio, parole in PAROLE_CHIAVE.items()
    }
    # A parita' di punti, o senza parole trovate, vince il primo della lista:
    # Segnalazioni creditizie, che e' anche l'ufficio con piu' reclami.
    return max(punteggi, key=punteggi.get)
