"""
Motorul NLP al aplicatiei.

Pasii, in ordine:
  1. Preprocesare: litere mici, fara diacritice, impartire in cuvinte,
     eliminarea cuvintelor de legatura si reducerea fiecarui cuvant la radacina
     (primele 5 litere: "genunchiul", "genunchii" -> "genun").
  2. Negatie: "nu am ...", "nu ma doare ...", "fara ...", "nici ..." scot
     simptomele din analiza pana la urmatoarea virgula / "dar" / "si".
  3. Clasificare: TF-IDF pe radacini + Regresie Logistica, antrenat pe 75% din date.
  4. Prag de siguranta: daca modelul nu e destul de sigur, recomanda medicul de familie.
  5. Explicatie: cuvintele care au tras spre primele 2 specialitati sunt evidentiate.
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

LUNGIME_RADACINA = 5

DIACRITICE = str.maketrans("ăâîșşțţ", "aaissst")

# Cuvinte care nu spun nimic despre specialitate (de legatura + "durere" generic)
STOPWORDS = {
    "a", "ai", "al", "ale", "am", "ar", "as", "asa", "asta", "au", "avea", "avut",
    "azi", "bine", "ca", "cam", "cand", "care", "cat", "cate", "ce", "cel", "cea",
    "cele", "ceva", "chiar", "ci", "cu", "cum", "da", "daca", "dar", "de", "deja",
    "din", "doar", "dupa", "el", "ea", "ei", "este", "eu", "fac", "face", "fi",
    "foarte", "fost", "iar", "il", "imi", "im", "in", "inca", "insa", "intr", "la",
    "le", "lor", "lui", "ma", "mai", "mea", "meu", "mi", "mie", "mult", "multa",
    "multe", "ne", "nici", "nimic", "nu", "pe", "pentru", "prea", "sa", "sau", "se",
    "si", "sunt", "te", "tot", "toata", "toate", "un", "una", "unei", "unui", "va",
    "simt", "simte", "doare", "dor", "durere", "dureri", "durerea", "rau", "tare",
    "mereu", "uneori", "parca", "cateva", "niste", "acum", "atunci", "ori", "decat",
    # timp si cantitati: nu tin de o anumita specialitate
    "doua", "trei", "patru", "cinci", "zi", "zile", "luna", "luni", "ore", "ani",
    "saptamana", "saptamani", "azi", "ieri", "seara", "dimineata", "timp", "timpul",
    "mare", "mari", "mic", "mica", "fiecare", "pot", "poate", "jos", "sus",
    "trebuie", "deloc",
}

# Cuvinte de durere: nu ajuta la clasificare, dar le aratam taiate cand sunt negate
CUVINTE_DURERE = {"durere", "dureri", "durerea", "doare", "dor"}

# Cuvinte care pornesc negatia: "fara febra", "nici palpitatii"
PORNESC_NEGATIA = {"fara", "nici", "niciun", "nicio"}

# Cuvinte care opresc negatia (pe langa semnele de punctuatie)
OPRESC_NEGATIA = {"dar", "insa", "ci", "iar", "si", "doar"}

# Functii normale ale corpului: "nu am pofta", "nu am aer", "nu imi vine ciclul"
# Aici lipsa lor ESTE simptomul, deci negatia nu se aplica.
FUNCTII_NORMALE = {
    "pofta", "aer", "aerul", "somn", "ciclu", "ciclul", "menstruatie", "menstruatia",
    "echilibru", "echilibrul", "putere", "energie", "miros", "mirosul", "gust", "gustul",
    "control", "voce", "vocea",
}

PUNCTUATIE = {".", ",", ";", "!", "?", ":"}


def normalizeaza(text: str) -> str:
    """Litere mici si fara diacritice: 'Mă Doare' -> 'ma doare'."""
    return text.lower().translate(DIACRITICE)


def radacina(cuvant_normalizat: str) -> str:
    """Radacina unui cuvant = primele 5 litere. Intoarce '' pentru cuvinte fara sens medical."""
    # "s-a", "mi-a", "n-am": pastram doar partea cea mai lunga
    parti = re.findall(r"[a-z]+", cuvant_normalizat)
    if not parti:
        return ""
    cuvant = max(parti, key=len)
    if len(cuvant) <= 2 or cuvant in STOPWORDS:
        return ""
    return cuvant[:LUNGIME_RADACINA]


def imparte_in_cuvinte(text: str) -> list:
    """
    Imparte textul in cuvinte si semne de punctuatie.
    Fiecare element este un dictionar:
      text     -> cuvantul exact cum l-a scris utilizatorul (pentru afisare)
      norm     -> cuvantul normalizat (litere mici, fara diacritice)
      radacina -> radacina folosita de model ('' daca nu conteaza)
      tip      -> 'normal', 'negat', 'pozitiv' sau 'pozitiv2' (completat mai tarziu)
    """
    cuvinte = []
    for bucata in re.findall(r"\w+(?:-\w+)*|[^\w\s]", text):
        norm = normalizeaza(bucata)
        cuvinte.append({
            "text": bucata,
            "norm": norm,
            "radacina": radacina(norm),
            "tip": "normal",
        })
    return cuvinte


def porneste_negatia(cuvinte: list, i: int) -> bool:
    """Verifica daca la pozitia i incepe o negatie a unui simptom."""
    norm = cuvinte[i]["norm"]

    if norm in PORNESC_NEGATIA:
        return True

    if norm in {"n-am", "n-a"}:
        return True

    # "nu am", "nu mai am", "nu ma doare", "nu ma mai doare", "nu ma sufoc"
    if norm == "nu":
        urmatorul = [c["norm"] for c in cuvinte[i + 1:i + 3] if c["norm"] != "mai"]
        return bool(urmatorul) and urmatorul[0] in {"am", "ma"}

    # "nu pot respira", "nu aud bine", "nu imi vine ciclul" -> sunt simptome, nu negatii
    return False


def marcheaza_negatiile(cuvinte: list) -> None:
    """Marcheaza cu tip='negat' simptomele aflate dupa o negatie, pana la capatul bucatii de fraza."""
    i = 0
    while i < len(cuvinte):
        if not porneste_negatia(cuvinte, i):
            i += 1
            continue

        # Adunam cuvintele afectate de negatie
        zona = []
        j = i + 1
        while j < len(cuvinte):
            norm = cuvinte[j]["norm"]
            if norm in PUNCTUATIE or norm in OPRESC_NEGATIA or porneste_negatia(cuvinte, j):
                break
            zona.append(cuvinte[j])
            j += 1

        # "nu am pofta de mancare" -> lipsa poftei e simptom, nu negam nimic
        lipsa_functie = any(c["norm"] in FUNCTII_NORMALE for c in zona)
        if not lipsa_functie:
            for c in zona:
                if c["radacina"] or c["norm"] in CUVINTE_DURERE:
                    c["tip"] = "negat"
        i = j


class ClasificatorSimptome:
    """TF-IDF pe radacini de cuvinte + Regresie Logistica."""

    MESAJ_MEDIC_FAMILIE = "Nu pot stabili, adresați-vă medicului de familie."

    def __init__(self, prag_incredere: float = 0.40):
        self.prag_incredere = prag_incredere
        self.vectorizer = TfidfVectorizer(token_pattern=r"\S+")
        # alpha mic = regularizare slaba -> probabilitati mai clare (in sklearn vechi: C = 1 / alpha)
        self.model = LogisticRegression(alpha=0.1, max_iter=1000)
        self.clase = []

    # ---------- Preprocesare ----------
    def text_pentru_model(self, cuvinte: list) -> str:
        """Pastreaza doar radacinile simptomelor care nu au fost negate."""
        return " ".join(c["radacina"] for c in cuvinte if c["radacina"] and c["tip"] != "negat")

    def preproceseaza(self, text: str) -> str:
        cuvinte = imparte_in_cuvinte(text)
        marcheaza_negatiile(cuvinte)
        return self.text_pentru_model(cuvinte)

    # ---------- Antrenare ----------
    def antreneaza(self, texte: list, etichete: list) -> None:
        texte_curate = [self.preproceseaza(t) for t in texte]
        X = self.vectorizer.fit_transform(texte_curate)
        self.model.fit(X, etichete)
        self.clase = [str(c) for c in self.model.classes_]

    def antreneaza_din_csv(self, cale_csv) -> pd.DataFrame:
        df = pd.read_csv(cale_csv, encoding="utf-8")
        self.antreneaza(df["text"].tolist(), df["specialty"].tolist())
        return df

    # ---------- Predictie ----------
    def prezice(self, text: str) -> dict:
        text = (text or "").strip()
        if not text:
            return {
                "status": "gol",
                "mesaj": "Vă rugăm să introduceți simptomele (text sau fișier .txt / .wav).",
                "top2": [],
                "cuvinte": [],
            }

        cuvinte = imparte_in_cuvinte(text)
        marcheaza_negatiile(cuvinte)

        relevante = [c for c in cuvinte if c["radacina"]]
        pozitive = [c for c in relevante if c["tip"] != "negat"]
        vocabular = self.vectorizer.vocabulary_
        cunoscute = [c for c in pozitive if c["radacina"] in vocabular]

        # 1. Toate simptomele au fost negate: "nu am dureri in piept si nu ma sufoc"
        if relevante and not pozitive:
            return {
                "status": "incert",
                "mesaj": self.MESAJ_MEDIC_FAMILIE,
                "motiv": "Toate simptomele menționate au fost negate.",
                "top2": [],
                "cuvinte": cuvinte,
            }

        # 2. Niciun simptom pe care modelul il cunoaste: "ma doare", "ma simt rau"
        if not cunoscute:
            return {
                "status": "vag",
                "mesaj": "Nu am recunoscut niciun simptom. Descrieți mai concret ce simțiți "
                         "și unde (ex.: „mă doare genunchiul când urc scările”).",
                "top2": [],
                "cuvinte": cuvinte,
            }

        # 3. Clasificare
        text_curat = self.text_pentru_model(cuvinte)
        X_nou = self.vectorizer.transform([text_curat])
        probabilitati = self.model.predict_proba(X_nou)[0]
        ordine = np.argsort(probabilitati)[::-1]
        top2 = [(self.clase[i], float(probabilitati[i])) for i in ordine[:2]]
        best_spec, best_scor = top2[0]

        # 4. Evidentiem cuvintele dupa specialitatea spre care trag cel mai mult:
        #    'pozitiv' -> prima specialitate, 'pozitiv2' -> a doua specialitate
        for c in cunoscute:
            ponderi = self.model.coef_[:, vocabular[c["radacina"]]]
            spre = np.argmax(ponderi)
            if ponderi[spre] > 0 and spre == ordine[0]:
                c["tip"] = "pozitiv"
            elif ponderi[spre] > 0 and spre == ordine[1]:
                c["tip"] = "pozitiv2"

        # 5. Prag de siguranta
        if best_scor < self.prag_incredere:
            return {
                "status": "incert",
                "mesaj": self.MESAJ_MEDIC_FAMILIE,
                "motiv": f"Nivelul de încredere ({best_scor:.0%}) este sub pragul de siguranță "
                         f"({self.prag_incredere:.0%}).",
                "top2": top2,
                "cuvinte": cuvinte,
                "text_procesat": text_curat,
            }

        return {
            "status": "ok",
            "mesaj": f"Specialitate recomandată: {best_spec}",
            "top2": top2,
            "cuvinte": cuvinte,
            "text_procesat": text_curat,
        }