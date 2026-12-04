"""Checks for prova_dal_vivo.py with a simulated screen and phone (no camera, no model)."""
import random
import time
import unittest

import numpy as np

import hand_tracking as app
import prova_dal_vivo as prova


class ScreenAndPhone:
    """The phone films the laptop screen: each frame shows the screen as it was `delay` ago."""

    def __init__(self, delay=0.12, fps=30, sees_screen=True):
        self.delay, self.period, self.sees_screen = delay, 1 / fps, sees_screen
        self.history = [(0.0, 0.0)]

    def show(self, img):
        h, w = img.shape[:2]
        self.history.append((time.perf_counter(), float(img[h // 2, w // 2].mean())))
        return 255  # no key pressed

    def read(self):
        time.sleep(self.period)
        seen_at = time.perf_counter() - self.delay
        value = [v for t, v in self.history if t <= seen_at][-1] if self.sees_screen else 90
        return True, np.full((48, 64, 3), value, np.uint8)


class DelayTests(unittest.TestCase):
    def test_measured_delay_matches_the_simulated_one(self):
        phone = ScreenAndPhone(delay=0.12)
        delays = prova.misura_ritardo(phone, phone.show, prove=5, pausa=(0.3, 0.4),
                                      rng=random.Random(1))
        self.assertEqual(len(delays), 5)
        self.assertNotIn(None, delays)
        # One frame (33 ms) of uncertainty on top of the true delay.
        self.assertGreaterEqual(np.median(delays), 110)
        self.assertLessEqual(np.median(delays), 120 + 40)

    def test_phone_not_seeing_the_screen_gives_a_clear_error(self):
        phone = ScreenAndPhone(sees_screen=False)
        with self.assertRaisesRegex(app.AppError, "Inquadra lo schermo"):
            prova.misura_ritardo(phone, phone.show, prove=1)

    def test_q_stops_the_test(self):
        phone = ScreenAndPhone()
        with self.assertRaises(prova.Interrotta):
            prova.misura_ritardo(phone, lambda img: ord("q"), prove=1)


class SummaryTests(unittest.TestCase):
    def test_accuracy_confusion_matrix_and_total_delay(self):
        risultati = [
            {"atteso": "Open palm", "riconosciuto": "Open palm"},
            {"atteso": "Open palm", "riconosciuto": None},
            {"atteso": "Closed fist", "riconosciuto": "Closed fist"},
            {"atteso": None, "riconosciuto": None},
        ]
        dati = prova.riassunto([100.0, None, 140.0], risultati, tempi_modello=[20, 30], fps=25)
        self.assertEqual(dati["corretti"], 3)
        self.assertEqual(dati["accuratezza"], 0.75)
        self.assertEqual(dati["per_gesto"]["Mano aperta"], 0.5)
        self.assertEqual(dati["matrice_confusione"]["Mano aperta"]["Nessun gesto"], 1)
        self.assertEqual(dati["ritardo_ms"]["mediana"], 120.0)
        self.assertEqual(dati["prove_ritardo_fallite"], 1)
        self.assertEqual(dati["ritardo_totale_stimato_ms"], 120 + 25 + 160)

    def test_mirrored_wrapper_flips_frames(self):
        frame = np.zeros((2, 3, 3), np.uint8)
        frame[:, 0] = 255

        class Camera:
            released = False
            def read(self):
                return True, frame.copy()
            def release(self):
                Camera.released = True

        wrapped = prova.Specchiata(Camera())
        self.assertEqual(wrapped.read()[1][0, 2, 0], 255)
        wrapped.release()
        self.assertTrue(Camera.released)


class DesktopFileTests(unittest.TestCase):
    def test_desktop_is_found_also_inside_onedrive(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as casa:
            (Path(casa) / "Desktop").mkdir()
            self.assertEqual(prova.cartella_desktop(casa), Path(casa) / "Desktop")
            (Path(casa) / "OneDrive" / "Desktop").mkdir(parents=True)
            self.assertEqual(prova.cartella_desktop(casa), Path(casa) / "OneDrive" / "Desktop")
        with tempfile.TemporaryDirectory() as vuota:
            self.assertEqual(prova.cartella_desktop(vuota), app.ROOT)

    def test_results_file_has_summary_on_top_and_full_data_below(self):
        import json, tempfile
        from pathlib import Path
        dati = prova.riassunto([100.0], [{"atteso": "Open palm", "riconosciuto": "Open palm"}],
                               tempi_modello=[20], fps=20)
        testo = prova.testo_risultati(dati, "http://192.168.1.17:8080/video")
        self.assertIn("Risultati TELEFONO", testo)
        self.assertIn("Accuratezza gesti: 1/1 = 100%", testo)
        self.assertIn("Risultati WEBCAM", prova.testo_risultati(dati, "0"))
        with tempfile.TemporaryDirectory() as cartella:
            percorso = prova.salva_sul_desktop(testo, dati, Path(cartella))
            contenuto = percorso.read_text(encoding="utf-8")
        self.assertTrue(percorso.name.startswith("Risultati prova mano "))
        self.assertTrue(contenuto.startswith(testo))
        completo = json.loads(contenuto.split("--- Dati completi (per l'analisi) ---\n")[1])
        self.assertEqual(completo["accuratezza"], 1.0)


if __name__ == "__main__":
    unittest.main()
