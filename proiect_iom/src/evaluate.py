"""
Evaluarea clasificatorului: 75% antrenare / 25% testare (impartire stratificata).
Rulare din folderul proiectului:  python src/evaluate.py
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.nlp_engine import ClasificatorSimptome  # noqa: E402

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# Fraze noi, scrise de noi, care NU sunt in setul de date (cazuri limita pentru documentatie)
TESTE_MANUALE = [
    "ma doare genunchiul",
    "Nu îmi mai vine menstruația de două luni",
    "Nu am dureri in piept si nici palpitatii, dar am arsuri la stomac dupa masa si balonare",
    "nu am febra si nici tuse, dar ma doare genunchiul cand alerg",
    "Nu pot respira cum trebuie si ma apasa in piept cand urc scarile",
    "nu ma doare nimic dar imi tiuie urechile",
    "am picioarele umflate seara si obosesc repede",
    "Nu am dureri in piept si nu ma sufoc deloc",
    "ma doare",
    "Astazi a plouat toata ziua si am iesit la cafea cu prietenii in parc",
    "",
]


def main():
    df = pd.read_csv(ROOT / "data" / "symptoms_dataset.csv", encoding="utf-8")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"].tolist(),
        df["specialty"].tolist(),
        test_size=0.25,
        stratify=df["specialty"].tolist(),
        random_state=42,
    )
    print(f"Total exemple: {len(df)} | Antrenare: {len(X_train)} (75%) | Testare: {len(X_test)} (25%)\n")

    clf = ClasificatorSimptome()
    clf.antreneaza(X_train, y_train)

    y_pred = []
    in_top2 = 0
    peste_prag = []  # (real, pred, scor, text) pentru predictiile acceptate
    sub_prag = []    # cazurile trimise la medicul de familie

    for text, real in zip(X_test, y_test):
        rez = clf.prezice(text)
        pred = rez["top2"][0][0] if rez["top2"] else "Necunoscut"
        scor = rez["top2"][0][1] if rez["top2"] else 0.0
        y_pred.append(pred)
        if real in [spec for spec, _ in rez["top2"]]:
            in_top2 += 1
        if rez["status"] == "ok":
            peste_prag.append((real, pred, scor, text))
        else:
            sub_prag.append((real, pred, scor, text))

    corecte_peste_prag = sum(1 for real, pred, _, _ in peste_prag if real == pred)

    print("--- REZULTATE PE SETUL DE TEST ---")
    print(f"Acuratețe Top-1 (fără prag):        {accuracy_score(y_test, y_pred):.1%}")
    print(f"Specialitatea corectă în Top-2:      {in_top2 / len(y_test):.1%}")
    print(f"Predicții peste pragul de {clf.prag_incredere:.0%}:      {len(peste_prag)} / {len(y_test)}")
    if peste_prag:
        print(f"Acuratețe pe predicțiile peste prag: {corecte_peste_prag / len(peste_prag):.1%}")
    print(f"Trimise la medicul de familie:       {len(sub_prag)} / {len(y_test)}\n")

    etichete = sorted(df["specialty"].unique())
    print("--- RAPORT DE CLASIFICARE (Top-1) ---")
    print(classification_report(y_test, y_pred, labels=etichete, digits=3, zero_division=0))

    print("--- MATRICE DE CONFUZIE (rânduri = real, coloane = prezis) ---")
    cm = confusion_matrix(y_test, y_pred, labels=etichete)
    scurt = [e[:6] for e in etichete]
    print(pd.DataFrame(cm, index=scurt, columns=scurt))

    print("\n--- GREȘELI PESTE PRAG (au primit o specialitate greșită) ---")
    gresite = [x for x in peste_prag if x[0] != x[1]]
    for real, pred, scor, text in gresite:
        print(f"  Real={real} -> Prezis={pred} ({scor:.0%}): {text}")
    if not gresite:
        print("  Nicio greșeală peste prag.")

    print("\n--- SUB PRAG (trimise la medicul de familie) ---")
    for real, pred, scor, text in sub_prag:
        print(f"  Real={real} | Top1={pred} ({scor:.0%}): {text}")

    # Model antrenat pe tot setul, ca in aplicatie
    print("\n--- CAZURI LIMITĂ (fraze noi: negație, fără diacritice, text vag/irelevant) ---")
    clf_complet = ClasificatorSimptome()
    clf_complet.antreneaza_din_csv(ROOT / "data" / "symptoms_dataset.csv")
    for text in TESTE_MANUALE:
        r = clf_complet.prezice(text)
        top2 = ", ".join(f"{spec} {scor:.0%}" for spec, scor in r["top2"]) or "-"
        pozitive = [c["text"] for c in r["cuvinte"] if c["tip"] == "pozitiv"]
        negate = [c["text"] for c in r["cuvinte"] if c["tip"] == "negat"]
        print(f'\n  "{text}"')
        print(f"     {r['status']}: {r['mesaj']}  | Top 2: {top2}")
        print(f"     evidențiate: {pozitive} | negate: {negate}")


if __name__ == "__main__":
    main()
