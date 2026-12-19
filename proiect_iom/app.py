import datetime
from pathlib import Path
from nicegui import run, ui

from src.audio_utils import transcrie_wav
from src.nlp_engine import ClasificatorSimptome

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "symptoms_dataset.csv"

# Antrenam modelul o singura data la pornirea aplicatiei
clasificator = ClasificatorSimptome()
clasificator.antreneaza_din_csv(DATA_CSV)

# Iconita si o scurta descriere afisata utilizatorului pentru fiecare specialitate
INFO_SPECIALITATI = {
    "Cardiologie": ("favorite", "Evaluarea inimii, tensiunii arteriale, palpitațiilor și durerilor toracice."),
    "Neurologie": ("psychology", "Evaluarea migrenelor, amețelilor, amorțelilor, tremurului și tulburărilor de echilibru."),
    "ORL": ("hearing", "Consult pentru urechi, nas, sinusuri, gât, voce și probleme de auz."),
    "Gastroenterologie": ("medication", "Evaluarea stomacului, refluxului, balonării și problemelor de digestie."),
    "Ortopedie": ("accessibility_new", "Consult pentru articulații, coloană, mușchi, ligamente și traumatisme."),
    "Ginecologie": ("pregnant_woman", "Evaluarea sănătății aparatului reproducător feminin, ciclului menstrual și zonei pelvine."),
    "Medicină de Familie": ("local_hospital", "Consult medical general pentru evaluare inițială și bilet de trimitere."),
}

EXEMPLE_RAPIDE = [
    ("Durere în piept", "Ma doare in piept cand urc scarile si simt ca raman fara aer, iar seara am palpitatii."),
    ("Negație mixtă", "Nu am dureri in piept si nici palpitatii, dar am arsuri la stomac dupa masa si balonare."),
    ("Ureche înfundată", "Imi zvacneste urechea dreapta si aud totul infundat de parca sunt sub apa."),
    ("Genunchi / spate", "M-a luat de sale cand am ridicat o cutie grea si imi trosneste genunchiul pe scari."),
    ("Ginecologie", "Am dureri menstruale insuportabile si ciclul menstrual imi intarzie de doua luni."),
]

ORE_DISPONIBILE = ["09:00", "10:30", "12:00", "14:00", "15:30", "17:00"]
PUNCTUATIE = {",", ".", ";", "!", "?", ":"}


@ui.page("/")
def pagina_principala():
    ui.colors(primary="#0f766e", secondary="#0284c7", positive="#059669")
    ui.query("body").style("background-color: #f1f5f9;")
    ui.query(".nicegui-content").classes("p-0 w-full")

    programari_salvate = []

    # --- Fereastra de ajutor (Ghid rapid) ---
    with ui.dialog() as dialog_ghid, ui.card().classes("max-w-lg w-full rounded-2xl p-6 gap-3"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("help_outline", color="teal-8").classes("text-2xl")
                ui.label("Cum se folosește aplicația").classes("text-lg font-bold text-slate-800")
            ui.button(icon="close", on_click=dialog_ghid.close).props("flat round dense")
        ui.separator()
        with ui.column().classes("gap-2 text-sm text-slate-600"):
            ui.label("1. Scrieți simptomele în limbaj obișnuit (cu sau fără diacritice) sau încărcați un fișier .txt / .wav.")
            ui.label("2. Apăsați «Analizează simptomele» pentru a primi primele 2 specialități orientative și cuvintele detectate.")
            ui.label("3. Exprimările negative (ex.: «nu am dureri în piept») sunt recunoscute și excluse din analiză.")
            ui.label("4. Dacă descrierea este neclară, aplicația recomandă consultul la medicul de familie.")
        with ui.row().classes("w-full justify-end mt-2"):
            ui.button("Am înțeles", on_click=dialog_ghid.close).props("unelevated color=primary")

    # --- Bara de sus (Header) ---
    with ui.header().classes("bg-white text-slate-800 border-b border-slate-200 px-0 py-3 shadow-xs"):
        with ui.row().classes("w-full max-w-6xl mx-auto px-6 items-center justify-between"):
            with ui.row().classes("items-center gap-3"):
                with ui.element("div").classes(
                    "w-10 h-10 rounded-xl bg-teal-700 text-white flex items-center justify-center"
                ):
                    ui.icon("medical_services").classes("text-xl")
                with ui.column().classes("gap-0"):
                    ui.label("MedTriaj RO").classes("text-lg font-bold text-slate-900 leading-tight")
                    ui.label("Orientare către specialitatea medicală potrivită").classes("text-xs text-slate-500")
            ui.button("Cum funcționează?", icon="help_outline", on_click=dialog_ghid.open).props(
                "flat dense color=primary"
            ).classes("normal-case font-medium")

    # --- Continut principal (aliniat cu header-ul) ---
    with ui.column().classes("w-full max-w-6xl mx-auto px-6 py-6 gap-5 items-stretch"):

        # 1. Avertisment medical permanent (cerinta HMI)
        with ui.row().classes(
            "w-full items-center gap-3 px-4 py-3 rounded-xl bg-amber-50 border border-amber-200 text-amber-950 no-wrap"
        ):
            ui.icon("health_and_safety", color="amber-8").classes("text-2xl shrink-0")
            ui.label(
                "Avertisment: Această aplicație are scop strict orientativ și NU înlocuiește consultul medical. "
                "În caz de urgență (durere severă în piept, dificultăți grave de respirație, pierderea cunoștinței), apelați imediat 112."
            ).classes("text-sm leading-snug")

        # 2. Zona principala pe 2 coloane curate
        with ui.row().classes("w-full gap-6 items-start flex-col lg:flex-row lg:flex-nowrap"):

            # === COLOANA STANGA: INTRODUCERE SIMPTOME ===
            with ui.column().classes("w-full lg:w-[44%] gap-4 shrink-0 items-stretch"):
                with ui.card().classes("w-full rounded-2xl p-6 gap-4 shadow-sm border border-slate-200 items-stretch"):
                    with ui.row().classes("w-full items-center gap-2"):
                        ui.icon("edit_note", color="teal-8").classes("text-2xl")
                        ui.label("1. Descrieți simptomele").classes("text-base font-bold text-slate-800")

                    camp_text = (
                        ui.textarea(
                            placeholder=(
                                "Descrieți ce simțiți în cuvintele dumneavoastră...\n"
                                "Ex.: Mă doare în piept când urc scările și simt că rămân fără aer."
                            )
                        )
                        .props("outlined autogrow rows=5")
                        .classes("w-full")
                    )

                    # Butoane principale aliniate pe un singur rand
                    with ui.row().classes("w-full gap-2 no-wrap"):
                        buton_analiza = (
                            ui.button("Analizează simptomele", icon="search")
                            .props("unelevated color=primary")
                            .classes("flex-1 rounded-xl py-2 font-semibold normal-case")
                        )
                        buton_sterge = (
                            ui.button("Șterge", icon="delete_outline")
                            .props("outline color=slate-7")
                            .classes("rounded-xl py-2 normal-case")
                        )

                    # Panou pliabil pentru incarcare fisiere (.txt / .wav)
                    with ui.expansion("Încarcă din fișier (.txt sau înregistrare .wav)", icon="upload_file").classes(
                        "w-full rounded-xl bg-slate-50 border border-slate-200 text-sm text-slate-700"
                    ):
                        with ui.column().classes("w-full p-2 gap-2 items-stretch"):
                            status_fisier = ui.label("Acceptă fișiere text (.txt) sau audio (.wav) în limba română.").classes(
                                "text-xs text-slate-500"
                            )

                            async def la_incarcare_fisier(e):
                                if hasattr(e, "file"):
                                    nume = e.file.name
                                    continut = await e.file.read()
                                else:
                                    nume = e.name
                                    continut = e.content.read()

                                if nume.lower().endswith(".txt"):
                                    text_fisier = continut.decode("utf-8", errors="replace").strip()
                                    if not text_fisier:
                                        ui.notify("Fișierul text este gol.", type="warning")
                                    else:
                                        camp_text.value = text_fisier
                                        status_fisier.text = f"Text încărcat din: {nume}"
                                        ruleaza_analiza()
                                elif nume.lower().endswith(".wav"):
                                    status_fisier.text = f"Se transcrie fișierul audio {nume}..."
                                    ok, rezultat = await run.io_bound(transcrie_wav, continut)
                                    if ok:
                                        camp_text.value = rezultat
                                        status_fisier.text = f"Transcris din {nume}"
                                        ruleaza_analiza()
                                    else:
                                        status_fisier.text = rezultat
                                        ui.notify(rezultat, type="negative")
                                else:
                                    ui.notify("Încărcați doar fișiere .txt sau .wav.", type="warning")

                                uploader.reset()

                            uploader = (
                                ui.upload(
                                    label="Selectează sau trage fișierul aici",
                                    auto_upload=True,
                                    max_files=1,
                                    on_upload=la_incarcare_fisier,
                                )
                                .props('accept=".txt,.wav" flat bordered color=teal-7')
                                .classes("w-full")
                            )

                    ui.separator()

                    # Sugestii rapide
                    with ui.column().classes("w-full gap-2 items-stretch"):
                        ui.label("Încercare rapidă:").classes("text-xs font-semibold text-slate-500")
                        with ui.row().classes("w-full gap-1.5 flex-wrap"):
                            for titlu, text_exemplu in EXEMPLE_RAPIDE:
                                def pune_exemplu(t=text_exemplu):
                                    camp_text.value = t
                                    ruleaza_analiza()

                                ui.button(titlu, on_click=pune_exemplu).props("outline dense size=sm color=teal-8").classes(
                                    "rounded-full px-3 normal-case text-xs"
                                )

            # === COLOANA DREAPTA: REZULTATE + PROGRAMARE ===
            with ui.column().classes("w-full lg:w-[56%] gap-4 flex-1 min-w-0 items-stretch"):
                zona_rezultate = ui.column().classes("w-full gap-4 items-stretch")
                zona_programari = ui.column().classes("w-full items-stretch")

                def arata_stare_initiala():
                    zona_rezultate.clear()
                    with zona_rezultate:
                        with ui.card().classes(
                            "w-full rounded-2xl p-10 items-center text-center gap-3 shadow-sm border border-slate-200"
                        ):
                            with ui.element("div").classes(
                                "w-14 h-14 rounded-2xl bg-teal-50 text-teal-700 flex items-center justify-center"
                            ):
                                ui.icon("biotech").classes("text-3xl")
                            ui.label("Aștept descrierea simptomelor").classes("text-base font-bold text-slate-800")
                            ui.label(
                                "Introduceți simptomele în stânga și apăsați «Analizează simptomele» pentru a vedea "
                                "specialitățile potrivite, cuvintele cheie detectate și opțiunea de programare."
                            ).classes("text-sm text-slate-500 max-w-md leading-relaxed")

                def arata_programari():
                    zona_programari.clear()
                    if not programari_salvate:
                        return
                    with zona_programari:
                        with ui.card().classes("w-full rounded-2xl p-5 gap-2 shadow-sm border border-slate-200 items-stretch"):
                            with ui.row().classes("items-center gap-2"):
                                ui.icon("event_available", color="positive").classes("text-xl")
                                ui.label("Programările dumneavoastră (simulate)").classes("text-sm font-bold text-slate-800")
                            for p in reversed(programari_salvate):
                                with ui.row().classes(
                                    "w-full justify-between items-center px-3.5 py-2.5 rounded-xl bg-emerald-50 border border-emerald-200 text-xs sm:text-sm"
                                ):
                                    ui.label(f"{p['specialitate']} — {p['nume']}").classes("font-semibold text-slate-800")
                                    ui.label(f"{p['data']} • {p['ora']}").classes("text-emerald-800 font-medium")

                def afiseaza_formular_programare(specialitate_implicita: str):
                    maine = (datetime.date.today() + datetime.timedelta(days=1)).isoformat()
                    optiuni = sorted(clasificator.clase) + ["Medicină de Familie"]

                    with ui.card().classes("w-full rounded-2xl p-6 gap-4 shadow-sm border border-slate-200 items-stretch"):
                        with ui.row().classes("w-full items-center justify-between"):
                            with ui.row().classes("items-center gap-2"):
                                ui.icon("calendar_month", color="teal-8").classes("text-2xl")
                                ui.label("3. Programare simulată").classes("text-base font-bold text-slate-800")
                            ui.badge("Simulare", color="grey-3").classes("text-slate-700 text-xs font-medium")

                        with ui.grid(columns=2).classes("w-full gap-3"):
                            sel_spec = ui.select(optiuni, value=specialitate_implicita, label="Specialitate").props("outlined dense")
                            inp_nume = ui.input(label="Nume și prenume", placeholder="Ex.: Popescu Andrei").props("outlined dense")
                            inp_data = ui.input(label="Data dorită", value=maine).props('outlined dense type="date"')
                            sel_ora = ui.select(ORE_DISPONIBILE, value="10:30", label="Ora").props("outlined dense")

                        zona_confirmare = ui.column().classes("w-full")

                        def confirma():
                            nume = (inp_nume.value or "").strip()
                            data_aleasa = (inp_data.value or "").strip()
                            zona_confirmare.clear()

                            if len(nume) < 3:
                                ui.notify("Introduceți numele complet al pacientului.", type="warning")
                                return
                            try:
                                if datetime.date.fromisoformat(data_aleasa) < datetime.date.today():
                                    ui.notify("Data programării nu poate fi în trecut.", type="warning")
                                    return
                            except ValueError:
                                ui.notify("Selectați o dată validă.", type="warning")
                                return

                            programari_salvate.append({
                                "specialitate": sel_spec.value,
                                "nume": nume,
                                "data": data_aleasa,
                                "ora": sel_ora.value,
                            })
                            with zona_confirmare:
                                with ui.row().classes(
                                    "w-full items-center gap-2 p-3 rounded-xl bg-emerald-50 border border-emerald-300 text-emerald-900 text-sm"
                                ):
                                    ui.icon("check_circle", color="positive").classes("text-xl")
                                    ui.label(
                                        f"Programare confirmată: {nume} • {sel_spec.value} • {data_aleasa} la {sel_ora.value}"
                                    ).classes("font-medium")

                            ui.notify("Programare simulată salvată!", type="positive")
                            arata_programari()

                        with ui.row().classes("w-full justify-end"):
                            ui.button("Confirmă programarea", icon="event_available", on_click=confirma).props(
                                "unelevated color=primary"
                            ).classes("rounded-xl normal-case font-semibold")

                def ruleaza_analiza():
                    rez = clasificator.prezice(camp_text.value)
                    zona_rezultate.clear()

                    with zona_rezultate:
                        # Mesaje clare pentru intrare goala sau text prea vag
                        if rez["status"] in ("gol", "vag"):
                            with ui.card().classes(
                                "w-full rounded-2xl p-5 bg-amber-50 border border-amber-300 items-stretch gap-1"
                            ):
                                with ui.row().classes("items-center gap-2"):
                                    ui.icon("info", color="amber-8").classes("text-2xl")
                                    ui.label(
                                        "Câmp gol" if rez["status"] == "gol" else "Sunt necesare mai multe detalii"
                                    ).classes("text-base font-bold text-amber-950")
                                ui.label(rez["mesaj"]).classes("text-sm text-amber-900")
                            return

                        e_ok = rez["status"] == "ok"
                        spec_recomandata = rez["top2"][0][0] if (e_ok and rez["top2"]) else "Medicină de Familie"
                        iconita, descriere_spec = INFO_SPECIALITATI.get(
                            spec_recomandata, ("local_hospital", "")
                        )

                        with ui.card().classes("w-full rounded-2xl p-6 gap-4 shadow-sm border border-slate-200 items-stretch"):
                            with ui.row().classes("w-full items-center gap-2"):
                                ui.icon("fact_check", color="teal-8").classes("text-2xl")
                                ui.label("2. Rezultatul orientativ").classes("text-base font-bold text-slate-800")

                            # Banner recomandare principala
                            stil_banner = "bg-teal-50 border-teal-200" if e_ok else "bg-amber-50 border-amber-200"
                            stil_icon = "bg-teal-100 text-teal-800" if e_ok else "bg-amber-100 text-amber-800"
                            with ui.row().classes(f"w-full p-4 rounded-xl border {stil_banner} items-center gap-3.5 no-wrap"):
                                with ui.element("div").classes(
                                    f"w-12 h-12 rounded-xl {stil_icon} flex items-center justify-center shrink-0"
                                ):
                                    ui.icon(iconita).classes("text-2xl")
                                with ui.column().classes("gap-0.5"):
                                    ui.label(
                                        spec_recomandata if e_ok else rez["mesaj"]
                                    ).classes("text-lg font-bold text-slate-900 leading-snug")
                                    ui.label(
                                        descriere_spec if e_ok else rez.get("motiv", descriere_spec)
                                    ).classes("text-xs text-slate-600")

                            # Bare de incredere pentru primele 2 specialitati
                            if rez["top2"]:
                                ui.label("Primele 2 specialități (nivel de încredere)").classes(
                                    "text-xs font-bold uppercase tracking-wide text-slate-500"
                                )
                                for loc, (spec, scor) in enumerate(rez["top2"], start=1):
                                    culoare_bara = "teal-7" if (loc == 1 and e_ok) else "blue-grey-4"
                                    with ui.column().classes("w-full gap-1"):
                                        with ui.row().classes("w-full justify-between items-center text-sm"):
                                            ui.label(f"{loc}. {spec}").classes("font-semibold text-slate-800")
                                            ui.label(f"{scor * 100:.1f}%").classes("font-bold text-slate-700")
                                        ui.linear_progress(value=scor, show_value=False, color=culoare_bara).props(
                                            "rounded size=10px"
                                        ).classes("w-full")

                            # Evidentierea cuvintelor in text
                            ui.separator()
                            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                                ui.label("Cuvinte care au contribuit la rezultat").classes(
                                    "text-xs font-bold uppercase tracking-wide text-slate-500"
                                )
                                with ui.row().classes("gap-2 text-xs"):
                                    if rez["top2"]:
                                        ui.label(f"Spre {rez['top2'][0][0]}").classes(
                                            "bg-teal-100 text-teal-900 font-semibold px-2 py-0.5 rounded"
                                        )
                                        ui.label(f"Spre {rez['top2'][1][0]}").classes(
                                            "bg-sky-100 text-sky-900 font-semibold px-2 py-0.5 rounded"
                                        )
                                    ui.label("Negat (exclus)").classes(
                                        "bg-rose-100 text-rose-800 line-through px-2 py-0.5 rounded"
                                    )

                            with ui.row().classes(
                                "w-full p-4 rounded-xl bg-slate-50 border border-slate-200 gap-x-1.5 gap-y-1.5 flex-wrap items-center"
                            ):
                                for c in rez["cuvinte"]:
                                    if c["tip"] == "pozitiv":
                                        ui.label(c["text"]).classes(
                                            "bg-teal-100 text-teal-900 font-semibold px-1.5 py-0.5 rounded"
                                        )
                                    elif c["tip"] == "pozitiv2":
                                        ui.label(c["text"]).classes(
                                            "bg-sky-100 text-sky-900 font-semibold px-1.5 py-0.5 rounded"
                                        )
                                    elif c["tip"] == "negat":
                                        ui.label(c["text"]).classes(
                                            "bg-rose-100 text-rose-800 line-through px-1.5 py-0.5 rounded"
                                        )
                                    else:
                                        extra = "-ml-1.5" if c["text"] in PUNCTUATIE else ""
                                        ui.label(c["text"]).classes(f"text-slate-700 {extra}")

                        # Formularul simulat de programare
                        afiseaza_formular_programare(spec_recomandata)

                def reseteaza():
                    camp_text.value = ""
                    arata_stare_initiala()

                buton_analiza.on_click(ruleaza_analiza)
                buton_sterge.on_click(reseteaza)
                arata_stare_initiala()


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="MedTriaj RO", port=8080, reload=False, show=True)