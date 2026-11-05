"""Регресія вердикту decide() на розмітці Слави (labels_2026-10-28.json: ознаки кадру + папка, у яку Слава його поклав).
Без cv2: лише cells/rim/вердикт вікна. Запуск: python3 -m unittest litter_algo.test_classify"""
import json
import os
import unittest

from litter_algo import classify as C
from litter_algo.classify import decide

LABELS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels_2026-10-28.json")))


def _got(name):
    v = LABELS[name]
    return decide(v["window"], v["cells"], v["rim"])


class TestDecideOnLabels(unittest.TestCase):
    def _check(self, label, expected):
        bad = [n for n, v in LABELS.items() if v["label"] == label and _got(n) != expected]
        self.assertEqual(bad, [], "%s: %d кадрів не %s" % (label, len(bad), expected))

    def test_clear_and_near_unchanged(self):
        self._check("clear", "clear")
        self._check("near", "near")

    def test_corner_cell_alone_is_not_near(self):
        """30.10.2026: порожній лоток, клітинка №2 = 0.43 (решта ≥0.5) — clear; та сама на 0.25 або інша клітинка на 0.43 — near."""
        ok = [0.91, 0.93, 0.43, 0.83, 0.88, 0.81, 0.87, 0.69]
        self.assertEqual(decide("empty", ok, None), "clear")
        self.assertEqual(decide("empty", ok[:2] + [0.225] + ok[3:], None), "near")  # чорний кіт збоку 26.10, поріг 0.24 (31.10)
        self.assertEqual(decide("empty", ok[:2] + [0.26] + ok[3:], None), "clear")  # порожній лоток 31.10 21:00
        self.assertEqual(decide("empty", [0.43] + ok[1:2] + [0.9] + ok[3:], None), "near")
        self.assertEqual(decide("empty", ok[:5] + [0.43] + ok[6:], None), "near")
        # 01.11.2026: той самий вектор із зайнятим вікном тепер «inside», а не «blocking». Клітинка №2 падає до 0.43
        # і на ПОРОЖНЬОМУ лотку (через фон за рамкою — див. SOFT_CELL вище), тож вона не є ознакою кота перед входом.
        # З її м'яким трактуванням розмітка Слави 01.11 дає «всередині» 85/85 замість 62/85, і в жодній із двох
        # розміток кіт ззовні не названий «всередині». На дозвіл чистки це не впливає: обидва вердикти її блокують.
        self.assertEqual(decide("occupied", ok, [0.5] * 4), "inside")
        self.assertEqual(decide("occupied", ok[:5] + [0.30] + ok[6:], [0.5] * 4), "blocking")   # справді закрита клітинка

    def test_lower_window_deviation_makes_near_inside(self):
        """Білий кіт у барабані, голова ззовні: вікно «порожнє», корпус закритий. Низ вікна не схожий на порожній → inside, інакше near."""
        import numpy as np
        from litter_algo import classify as C
        cells = [0.9, 0.9, 0.9, 0.9, 0.9, 0.3, 0.9, 0.9]
        ex = C._library()[0]
        self.assertEqual(decide("empty", cells, None, ex), "near")
        bad = ex.copy()
        bad[32:] += 0.6
        self.assertEqual(decide("empty", cells, None, bad), "inside")
        self.assertEqual(decide("empty", [0.9] * 5 + [0.9] * 3, None, bad), "clear")
        self.assertEqual(decide("empty", [0.3] + [0.9] * 7, None, bad), "near")   # закрита верхня клітинка: низ вікна не вирішує

    def test_blocking_and_inside(self):
        self._check("blocking", "blocking")
        self._check("inside_blk", "blocking")   # Слава перекладав з inside: кіт ззовні, корпус закритий
        self._check("inside_ok", "inside")

    def test_empty_frame_in_inside_is_clear(self):
        """Єдиний кадр у inside, де Слава бачить порожньо (petbox-safe-clean-frames/20261026-070510-389): додано в бібліотеку еталонів, f 0.114→0.""" 
        v = LABELS["petbox-safe-clean-frames/20261026-070510-389.jpg"]
        self.assertEqual((v["label"], v["window"]), ("clear", "empty"))
        self.assertEqual(_got("petbox-safe-clean-frames/20261026-070510-389.jpg"), "clear")

    def test_nothing_occupied_becomes_clear(self):
        bad = [n for n, v in LABELS.items() if v["label"] in ("inside_ok", "inside_blk", "blocking", "inside_empty") and _got(n) == "clear"]
        self.assertEqual(bad, [])


class WindowState(unittest.TestCase):
    """Правило «вікно порожнє» рішають верхні 2/3 (01.11.2026): нижня смуга — сітка й пісок, вона пливе
    після кожного візиту й тримала f порожнього лотка рівно на порозі."""

    def test_top_decides_not_bottom(self):
        # саме випадок 19:27: усе вікно трохи за порогом (0.104), а верхні 2/3 чисті
        self.assertEqual(C.window_state(f=0.104, g=0.090, ftop=0.021), "empty")

    def test_dirty_top_blocks(self):
        # кіт у барабані: f_top на розмітці >= 0.229, тобто далеко за порогом
        self.assertEqual(C.window_state(f=0.55, g=0.49, ftop=0.46), "occupied")

    def test_whole_window_still_capped(self):
        # навіть із чистим верхом усе вікно не може відрізнятись як завгодно сильно
        self.assertEqual(C.window_state(f=0.40, g=0.10, ftop=0.02), "occupied")

    def test_g_still_blocks(self):
        self.assertEqual(C.window_state(f=0.05, g=0.30, ftop=0.02), "occupied")

    def test_none_is_refusal(self):
        self.assertEqual(C.window_state(f=None, g=None, ftop=None), "occupied")

    def test_top_rows_are_two_thirds(self):
        self.assertEqual((C.TOP_ROWS.start, C.TOP_ROWS.stop), (0, 32))


class TestBlockMax(unittest.TestCase):
    """g не має народжуватись із самої крайки кропа (05.11.2026)."""

    def _df(self):
        import numpy as np
        return np.zeros((48, 64), np.float32)

    def test_edge_ring_alone_gives_small_g(self):
        """Відхилення лише у смужці по краю кропа (так виглядає край рамки вікна, що заліз у кроп)."""
        df = self._df()
        m = C.G_MARGIN
        df[:m, :] = 1.0
        df[-m:, :] = 1.0
        df[:, :m] = 1.0
        df[:, -m:] = 1.0
        self.assertLess(C.block_max(df), C.G_MAX)

    def test_cat_in_one_corner_still_caught(self):
        """Кіт, що закрив лише куток вікна, лишається «зайнятим»: блоків як було, 12."""
        df = self._df()
        df[C.G_MARGIN:16, C.G_MARGIN:16] = 1.0
        self.assertGreater(C.block_max(df), C.G_MAX)

    def test_zero_margin_is_plain_block_mean(self):
        import numpy as np
        df = np.random.RandomState(0).rand(48, 64).astype(np.float32)
        old_margin, old_w = C.G_MARGIN, C._G_W
        try:
            C.G_MARGIN, C._G_W = 0, None
            self.assertAlmostEqual(C.block_max(df), float(df.reshape(3, 16, 4, 16).mean(axis=(1, 3)).max()), places=5)
        finally:
            C.G_MARGIN, C._G_W = old_margin, old_w


if __name__ == "__main__":
    unittest.main()
