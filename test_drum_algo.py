"""Тести чистої логіки drum_algo.inside_run (без cv2): python3 -m unittest test_drum_algo"""
import unittest

from drum_algo import evidence_ok, inside_run, soften


class InsideRunTest(unittest.TestCase):
    def test_all_inside(self):
        self.assertEqual(inside_run(["inside"] * 3), 3)

    def test_two_of_three_with_last_inside(self):
        self.assertEqual(inside_run(["inside", "near", "inside"]), 1)
        self.assertEqual(inside_run(["near", "inside", "inside"]), 2)

    def test_last_not_inside(self):
        self.assertEqual(inside_run(["inside", "inside", "clear"]), 0)

    def test_single_inside_not_enough(self):
        self.assertEqual(inside_run(["clear", "clear", "inside"]), 0)
        self.assertEqual(inside_run(["inside"]), 0)

    def test_empty_or_other_classes(self):
        self.assertEqual(inside_run([]), 0)
        self.assertEqual(inside_run(["blocking", "blocking", "unknown"]), 0)

    def test_error_means_fallback(self):
        self.assertIsNone(inside_run(["inside", "error", "inside"]))
        self.assertIsNone(inside_run(["error", "error"]))


CELLS_OK = [0.46, 0.43, 0.46, 0.6, 0.79, 0.59, 0.78, 0.57]
RIM_OK = [0.37, 0.36, 0.29, 0.73]
F_CAT = 0.58   # 28.10 07:38 / 29.10 00:17: f 0.4–0.86
F_EMPTY = 0.14   # 29.10 16:11 порожній лоток


class SoftenTest(unittest.TestCase):
    def test_cat_in_window_cells_slightly_low(self):   # 29.10 00:17:30 та 28.10 07:38
        self.assertEqual(soften("blocking", "occupied", CELLS_OK, RIM_OK, F_CAT), "inside")

    def test_empty_tray_weak_feature(self):   # 29.10 16:11:22: порожній лоток, клітинки 0.43–0.45
        self.assertEqual(soften("blocking", "occupied", CELLS_OK, RIM_OK, F_EMPTY), "blocking")
        self.assertEqual(soften("blocking", "occupied", CELLS_OK, RIM_OK, 0.299), "blocking")
        self.assertEqual(soften("blocking", "occupied", CELLS_OK, RIM_OK), "blocking")

    def test_cat_in_front_cells_low(self):
        self.assertEqual(soften("blocking", "occupied", [0.30] + CELLS_OK[1:], RIM_OK, F_CAT), "blocking")
        self.assertEqual(soften("blocking", "occupied", [0.12] + CELLS_OK[1:], RIM_OK, F_CAT), "blocking")

    def test_rim_covered(self):
        self.assertEqual(soften("blocking", "occupied", CELLS_OK, [0.37, 0.0, 0.29, 0.73], F_CAT), "blocking")
        self.assertEqual(soften("blocking", "occupied", CELLS_OK, [0.37, 0.24, 0.29, 0.73], F_CAT), "blocking")

    def test_other_classes_untouched(self):
        for c in ("clear", "near", "inside", "unknown"):
            self.assertEqual(soften(c, "occupied", CELLS_OK, RIM_OK, F_CAT), c)
        self.assertEqual(soften("blocking", "unknown", CELLS_OK, RIM_OK), "blocking")

    def test_missing_metrics(self):
        self.assertEqual(soften("blocking", "occupied", None, RIM_OK, F_CAT), "blocking")
        self.assertEqual(soften("blocking", "occupied", CELLS_OK, None, F_CAT), "blocking")


class TestEvidence(unittest.TestCase):
    """Сильна ознака зайнятого вікна для хвоста «inside» (05.11.2026)."""

    def test_weak_window_is_not_inside(self):
        # подія 05.11 17:12: порожній барабан, вікно «зайняте» лише через g на 2 % вище порога
        self.assertFalse(evidence_ok([("inside", 0.118, 0.077), ("inside", 0.106, 0.071), ("inside", 0.111, 0.073)]))

    def test_real_cat_passes(self):
        self.assertTrue(evidence_ok([("inside", 0.566, 0.549)]))          # білий, 04.11 23:44
        self.assertTrue(evidence_ok([("inside", 0.825, 0.792)]))          # 04.11 12:43
        self.assertTrue(evidence_ok([("inside", 0.12, 0.25)]))            # сильний лише f_top
        self.assertTrue(evidence_ok([("inside", 0.31, 0.05)]))            # сильний лише f

    def test_max_over_tail_not_min(self):
        """Сумнів — на користь «кіт там є»: досить одного сильного кадру в хвості."""
        self.assertTrue(evidence_ok([("inside", 0.05, 0.02), ("inside", 0.60, 0.55)]))

    def test_no_metrics_keeps_old_behaviour(self):
        self.assertTrue(evidence_ok([("inside", None, None)]))


if __name__ == "__main__":
    unittest.main()
