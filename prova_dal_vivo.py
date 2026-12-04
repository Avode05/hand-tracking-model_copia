"""Prova dal vivo: misura il ritardo e l'accuratezza dei gesti con una fotocamera vera.

Uso (telefono via Wi-Fi, poi webcam del portatile per confrontare):
    python prova_dal_vivo.py --camera http://192.168.1.20:8080/video
    python prova_dal_vivo.py --camera 0

Parte 1, ritardo: la finestra diventa bianca all'improvviso; il telefono, che inquadra lo
schermo del portatile, se ne accorge dopo un certo tempo. Quel tempo è il ritardo
"dalla realtà al computer": esposizione, compressione, Wi-Fi, decodifica, più il tempo
di aggiornamento dello schermo (circa 10-30 ms, che resta incluso nella misura).

Parte 2, gesti: la finestra chiede un gesto alla volta, in ordine casuale. Dopo il conto
alla rovescia si tiene il gesto fermo; vince l'etichetta vista più spesso in quell'intervallo.

I risultati finiscono nel terminale e in exports/ (JSON e CSV), cartella ignorata da git.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np

import hand_tracking as app
from gestures import classify_gesture

GESTI = {"Open palm": "Mano aperta", "Closed fist": "Pugno chiuso",
         "Peace sign": "Segno di pace (V)", "OK sign": "OK",
         None: "Nessun gesto"}
FINESTRA = "Prova dal vivo"
SPAZIO, ESCI = 32, (ord("q"), ord("Q"), 27)
NERO, BIANCO = (0, 0, 0), (255, 255, 255)


class Interrotta(Exception):
    pass


class Specchiata:
    """Per le app che trasmettono un'immagine già specchiata (fotocamera frontale)."""

    def __init__(self, camera):
        self.camera = camera

    def read(self):
        ok, frame = self.camera.read()
        return ok, (cv2.flip(frame, 1) if ok and frame is not None else frame)

    def __getattr__(self, name):
        return getattr(self.camera, name)


def leggi(camera):
    ok, frame = camera.read()
    if not ok or frame is None:
        raise app.AppError("La fotocamera ha smesso di mandare immagini.")
    return frame, time.perf_counter()


def luminosita(frame):
    """Luminosità media (0-255) del centro dell'immagine: lì deve stare lo schermo."""
    h, w = frame.shape[:2]
    centro = frame[h // 4:3 * h // 4, w // 4:3 * w // 4]
    return float(cv2.cvtColor(centro, cv2.COLOR_BGR2GRAY).mean())


def schermo(colore, righe, anteprima=None, size=(720, 1280)):
    """Finestra a tinta unita con istruzioni e, in basso a destra, l'anteprima della fotocamera."""
    img = np.full((*size, 3), colore, np.uint8)
    for i, riga in enumerate(righe):
        app.chip(img, riga, 24, 24 + i * 46, scale=0.7)
    if anteprima is not None:
        h = size[0] // 4
        w = max(1, round(anteprima.shape[1] * h / anteprima.shape[0]))
        img[-h - 16:-16, -w - 16:-16] = cv2.resize(anteprima, (w, h))
    return img


def mostra_con_opencv(img):
    cv2.imshow(FINESTRA, img)
    return cv2.waitKey(1) & 0xFF


def controlla_tasto(tasto):
    if tasto in ESCI:
        raise Interrotta


def attendi_spazio(camera, mostra, righe):
    """Mostra le istruzioni e l'anteprima finché non si preme SPAZIO."""
    while True:
        frame, _ = leggi(camera)
        tasto = mostra(schermo((40, 30, 25), righe + ["Premi SPAZIO per iniziare, Q per uscire"],
                               frame))
        controlla_tasto(tasto)
        if tasto == SPAZIO:
            return


def guarda(camera, mostra, colore, righe, secondi):
    """Mostra un colore per un certo tempo; restituisce le luminosità viste nell'ultimo terzo."""
    valori, fine = [], time.perf_counter() + secondi
    while time.perf_counter() < fine:
        frame, _ = leggi(camera)
        valori.append(luminosita(frame))
        controlla_tasto(mostra(schermo(colore, righe, frame)))
    return valori[len(valori) * 2 // 3:] or valori


def misura_ritardo(camera, mostra, prove=10, timeout=3.0, pausa=(0.8, 1.6), rng=random):
    """Restituisce i ritardi in millisecondi (None se una prova non ha visto il lampo)."""
    nero = float(np.median(guarda(camera, mostra, NERO, ["Calibrazione: nero"], 1.5)))
    bianco = float(np.median(guarda(camera, mostra, BIANCO, ["Calibrazione: bianco"], 1.5)))
    if bianco - nero < 25:
        raise app.AppError(
            f"Il telefono non vede bene lo schermo (luminosità nero {nero:.0f}, bianco {bianco:.0f}). "
            "Inquadra lo schermo del portatile in modo che riempia il centro dell'immagine.")
    soglia = nero + 0.5 * (bianco - nero)
    ritardi = []
    for i in range(prove):
        testo = [f"Ritardo: prova {i + 1} di {prove}"]
        guarda(camera, mostra, NERO, testo, rng.uniform(*pausa))
        controlla_tasto(mostra(schermo(BIANCO, testo)))
        acceso = time.perf_counter()          # da qui lo schermo è bianco
        misura = None
        while time.perf_counter() - acceso < timeout:
            frame, ricevuto = leggi(camera)
            if luminosita(frame) > soglia:
                misura = (ricevuto - acceso) * 1000
                break
            controlla_tasto(mostra(schermo(BIANCO, testo, frame)))
        ritardi.append(misura)
    return ritardi


class Riconoscitore:
    """Lo stesso percorso dell'app: riduzione a 640 px, RGB, modello, tracking, regole, latch."""

    def __init__(self, landmarker):
        import mediapipe as mp
        self.mp, self.landmarker = mp, landmarker
        self.tracks, self.timestamp, self.tempi_modello = app.HandTracks(), -1, []

    def elabora(self, frame, istante):
        height, width = frame.shape[:2]
        ratio = min(1.0, 640 / width)
        small = cv2.resize(frame, (round(width * ratio), max(1, round(height * ratio))))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        self.timestamp = max(self.timestamp + 1, int(istante * 1000))
        inizio = time.perf_counter()
        result = self.landmarker.detect_for_video(image, self.timestamp)
        self.tempi_modello.append((time.perf_counter() - inizio) * 1000)
        points = [np.array([(p.x, p.y, p.z) for p in hand]) for hand in result.hand_landmarks]
        states = self.tracks.update(points, istante)
        vista, etichetta = cv2.flip(frame, 1), None
        for i, state in enumerate(states):
            world = [(p.x, p.y, p.z) for p in result.hand_world_landmarks[i]]
            gesto = state.gesture.update(
                classify_gesture(world, points[i][:, :2] * [width, height]), istante)
            app.draw_hand(vista, state.points, result.handedness[i][0].category_name, gesto)
            if i == 0:
                etichetta = gesto
        return vista, etichetta


def prova_gesti(camera, riconoscitore, mostra, sequenza, preparazione=3.0, tenuta=1.5,
                al_cambio=None):
    """Per ogni gesto atteso registra quello riconosciuto più spesso durante la tenuta."""
    risultati, istanti = [], []
    for n, atteso in enumerate(sequenza, 1):
        if al_cambio:
            al_cambio(atteso)                 # usato solo dai test con il telefono simulato
        nome = GESTI[atteso]
        inizio, visti = time.perf_counter(), []
        while (trascorso := time.perf_counter() - inizio) < preparazione + tenuta:
            frame, istante = leggi(camera)
            istanti.append(istante)
            vista, etichetta = riconoscitore.elabora(frame, istante)
            if trascorso < preparazione:
                stato = f"Prepara: {nome}   {preparazione - trascorso:.0f}"
            else:
                stato = f"TIENI: {nome}"
                visti.append(etichetta)
            app.chip(vista, f"Gesto {n} di {len(sequenza)}", 20, 20, scale=0.7)
            app.chip(vista, stato, 20, 70, scale=0.9)
            controlla_tasto(mostra(vista))
        conteggio = Counter(visti)
        riconosciuto = conteggio.most_common(1)[0][0] if visti else None
        risultati.append({"atteso": atteso, "riconosciuto": riconosciuto,
                          "quota_corretta": round(conteggio[atteso] / max(len(visti), 1), 3),
                          "fotogrammi": len(visti)})
    fps = (len(istanti) - 1) / (istanti[-1] - istanti[0]) if len(istanti) > 1 else 0.0
    return risultati, fps


def riassunto(ritardi, risultati, tempi_modello=(), fps=0.0):
    validi = [r for r in ritardi if r is not None]
    dati = {"ritardo_ms": None, "prove_ritardo_fallite": len(ritardi) - len(validi)}
    if validi:
        dati["ritardo_ms"] = {"mediana": round(float(np.median(validi)), 1),
                              "minimo": round(min(validi), 1), "massimo": round(max(validi), 1),
                              "prove": len(validi)}
    if risultati:
        nomi = list(GESTI.values())
        matrice = {a: {b: 0 for b in nomi} for a in nomi}
        for r in risultati:
            matrice[GESTI[r["atteso"]]][GESTI[r["riconosciuto"]]] += 1
        per_gesto = {a: round(riga[a] / sum(riga.values()), 3)
                     for a, riga in matrice.items() if sum(riga.values())}
        giusti = sum(r["atteso"] == r["riconosciuto"] for r in risultati)
        dati.update(accuratezza=round(giusti / len(risultati), 3), corretti=giusti,
                    totale=len(risultati), per_gesto=per_gesto, matrice_confusione=matrice,
                    fps=round(fps, 1))
    if tempi_modello:
        dati["modello_ms_mediana"] = round(float(np.median(tempi_modello)), 1)
    if validi and tempi_modello:
        # Dal gesto vero all'etichetta: trasporto + modello + conferma del latch (0,16 s)
        dati["ritardo_totale_stimato_ms"] = round(
            dati["ritardo_ms"]["mediana"] + dati["modello_ms_mediana"] + 160, 1)
    return dati


def testo_risultati(dati, sorgente):
    """Il riepilogo in parole semplici: lo stesso testo va nel terminale e nel file sul Desktop."""
    tipo = "TELEFONO" if str(sorgente).lower().startswith(app.STREAM_SCHEMES) else "WEBCAM"
    righe = [f"=== Risultati {tipo} ({sorgente}) - {datetime.now():%d/%m/%Y %H:%M} ==="]
    r = dati.get("ritardo_ms")
    if r:
        righe.append(f"Ritardo immagine: mediana {r['mediana']} ms (min {r['minimo']}, max {r['massimo']}, "
                     f"{r['prove']} prove; fallite {dati['prove_ritardo_fallite']})")
    if "accuratezza" in dati:
        righe.append(f"Accuratezza gesti: {dati['corretti']}/{dati['totale']} = {dati['accuratezza']:.0%}"
                     f"   ({dati['fps']} fotogrammi al secondo)")
        for nome, quota in dati["per_gesto"].items():
            righe.append(f"  {nome:20s} {quota:.0%}")
        nomi = [n for n in GESTI.values() if n in dati["per_gesto"]]
        righe.append("Matrice di confusione (righe = gesto chiesto, colonne = gesto riconosciuto):")
        righe.append(" " * 22 + "".join(f"{n[:12]:>13s}" for n in GESTI.values()))
        for a in nomi:
            righe.append(f"  {a:20s}" + "".join(f"{dati['matrice_confusione'][a][b]:>13d}"
                                                for b in GESTI.values()))
    if "modello_ms_mediana" in dati:
        righe.append(f"Tempo del modello per fotogramma: {dati['modello_ms_mediana']} ms")
    if "ritardo_totale_stimato_ms" in dati:
        righe.append(f"Dal gesto all'etichetta (stima): {dati['ritardo_totale_stimato_ms']} ms")
    return "\n".join(righe) + "\n"


def cartella_desktop(casa=None):
    """Il Desktop dell'utente, anche se sincronizzato con OneDrive; altrimenti la cartella del progetto."""
    casa = Path(casa) if casa else Path.home()
    for candidata in (casa / "OneDrive" / "Desktop", casa / "OneDrive" / "Scrivania",
                      casa / "Desktop", casa / "Scrivania"):
        if candidata.is_dir():
            return candidata
    return app.ROOT


def salva_sul_desktop(testo, dati, cartella=None):
    """Un solo file di testo da aprire, copiare e incollare: riepilogo in alto, dati completi sotto."""
    cartella = cartella or cartella_desktop()
    percorso = cartella / datetime.now().strftime("Risultati prova mano %Y-%m-%d %H-%M-%S.txt")
    dettagli = json.dumps(dati, indent=2, ensure_ascii=False)
    percorso.write_text(testo + "\n--- Dati completi (per l'analisi) ---\n" + dettagli + "\n",
                        encoding="utf-8")
    return percorso


def apri(percorso):
    """Apre il file con il programma predefinito (Blocco note su Windows), se possibile."""
    try:
        if sys.platform == "win32":
            import os
            os.startfile(percorso)
            return True
    except OSError:
        pass
    return False


def salva(dati, risultati, sorgente, cartella=app.ROOT / "exports"):
    cartella.mkdir(exist_ok=True)
    nome = datetime.now().strftime("prova_%Y%m%d_%H%M%S")
    base = {"data": datetime.now().isoformat(timespec="seconds"), "sorgente": sorgente}
    (cartella / f"{nome}.json").write_text(json.dumps({**base, **dati}, indent=2,
                                                      ensure_ascii=False), encoding="utf-8")
    with open(cartella / f"{nome}.csv", "w", newline="", encoding="utf-8") as f:
        scrittore = csv.writer(f)
        scrittore.writerow(["gesto_chiesto", "gesto_riconosciuto", "quota_corretta", "fotogrammi"])
        for r in risultati:
            scrittore.writerow([GESTI[r["atteso"]], GESTI[r["riconosciuto"]],
                                r["quota_corretta"], r["fotogrammi"]])
    return cartella / f"{nome}.json"


def main(argv=None, mostra=mostra_con_opencv, al_cambio=None):
    parser = argparse.ArgumentParser(description="Misura ritardo e accuratezza dal vivo")
    parser.add_argument("--camera", default="0", help="numero della webcam o indirizzo del telefono")
    parser.add_argument("--model", type=Path, default=app.DEFAULT_MODEL)
    parser.add_argument("--prove-ritardo", type=int, default=10)
    parser.add_argument("--ripetizioni", type=int, default=4, help="volte per ogni gesto")
    parser.add_argument("--solo", choices=("ritardo", "gesti"))
    parser.add_argument("--source-mirrored", action="store_true")
    parser.add_argument("--seme", type=int, default=None, help="per ripetere lo stesso ordine")
    args = parser.parse_args(argv)
    camera, ritardi, risultati, fps, riconoscitore = None, [], [], 0.0, None
    try:
        sorgente = app.parse_source(args.camera)
        if isinstance(sorgente, str):
            camera = app.NetworkCamera(sorgente)
        else:
            backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
            camera = cv2.VideoCapture(sorgente, backend)
        if not camera.isOpened():
            raise app.AppError(app.camera_help(sorgente))
        if args.source_mirrored:
            camera = Specchiata(camera)
        if mostra is mostra_con_opencv:
            cv2.namedWindow(FINESTRA, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(FINESTRA, 1280, 720)
        rng = random.Random(args.seme)
        if args.solo != "gesti":
            attendi_spazio(camera, mostra, [
                "PARTE 1 - RITARDO",
                "Punta il telefono verso QUESTO schermo, che riempia il centro dell'inquadratura.",
                "Abbassa le luci se lo schermo riflette. La finestra lampeggerà bianco e nero."])
            ritardi = misura_ritardo(camera, mostra, args.prove_ritardo, rng=rng)
        if args.solo != "ritardo":
            attendi_spazio(camera, mostra, [
                "PARTE 2 - GESTI",
                "Rimetti il telefono a inquadrare te. Una mano alla volta, a circa 1 metro.",
                "Fai il gesto chiesto e tienilo fermo quando compare TIENI."])
            sequenza = list(GESTI) * args.ripetizioni
            rng.shuffle(sequenza)
            with app.create_landmarker(app.ensure_model(args.model)) as landmarker:
                riconoscitore = Riconoscitore(landmarker)
                risultati, fps = prova_gesti(camera, riconoscitore, mostra, sequenza,
                                             al_cambio=al_cambio)
        dati = riassunto(ritardi, risultati,
                         riconoscitore.tempi_modello if riconoscitore else (), fps)
        testo = testo_risultati(dati, args.camera)
        print("\n" + testo)
        salva(dati, risultati, args.camera)          # copia tecnica in exports/
        file_testo = salva_sul_desktop(testo, dati)
        print("=" * 70)
        print(f"FATTO. I risultati sono in questo file:\n  {file_testo}")
        print("Aprilo, seleziona tutto (Ctrl+A), copia (Ctrl+C) e incollalo nella chat.")
        print("=" * 70)
        apri(file_testo)
        return 0
    except Interrotta:
        print("Prova interrotta: nessun risultato salvato.")
        return 0
    except (app.AppError, OSError, RuntimeError, ValueError, ImportError, cv2.error) as exc:
        print(f"Prova dal vivo: {exc}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
            if mostra is mostra_con_opencv:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
