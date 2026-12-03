import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from smartfit.data import TESTS, OK, BACK
from smartfit.engine import BaselineEngine, EngineV4, calculate_angle, record_from_keypoints


class TestAngles(unittest.TestCase):
    def test_right_angle(self):
        self.assertEqual(calculate_angle((0, 1), (0, 0), (1, 0)), 90.0)

    def test_straight_line(self):
        self.assertEqual(calculate_angle((-1, 0), (0, 0), (1, 0)), 180.0)


class TestV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = EngineV4()

    def test_all_12_actions(self):
        for t in TESTS:
            with self.subTest(t["id"]):
                self.assertEqual(self.e.evaluate(t)["action_type"], t["expected_action"])

    def test_back_error_never_counted_as_correct(self):
        """Безпека: кут спини < 75 не може дати «правильно» (виправлення T-08)."""
        for back in (40, 58, 61, 69.4, 74.9):
            r = dict(knee_angle=95, back_angle=back, knee_valgus_deg=4, min_conf=0.9, error_streak=0, offset=0)
            res = self.e.evaluate(r)
            self.assertIn(BACK, res["errors"]); self.assertEqual(res["rep_counted"], 0)

    def test_grey_zone_no_immediate_voice(self):
        r = dict(knee_angle=95, back_angle=69.4, knee_valgus_deg=4, min_conf=0.9, error_streak=0, offset=0)
        self.assertEqual(self.e.evaluate(r)["action_type"], "review")

    def test_low_confidence_no_voice(self):
        """Виправлення T-09: впевненість 0.65-0.79 не запускає миттєвий голос."""
        r = dict(knee_angle=95, back_angle=42, knee_valgus_deg=4, min_conf=0.70, error_streak=0, offset=0)
        self.assertEqual(self.e.evaluate(r)["action_type"], "review")

    def test_multilabel(self):
        r = dict(knee_angle=96, back_angle=37, knee_valgus_deg=19, min_conf=0.88, error_streak=0, offset=0)
        self.assertEqual(self.e.evaluate(r)["errors"], [BACK, "зведення колін"])

    def test_frontal_camera_pauses(self):
        r = dict(knee_angle=95, back_angle=90, knee_valgus_deg=4, min_conf=0.9, shoulder_ratio=0.9)
        res = self.e.evaluate(r)
        self.assertEqual(res["action_type"], "pause"); self.assertIn("боком", res["hint"])

    def test_keypoints_pipeline(self):
        kp = dict(shoulder=(0.50, 0.20, 0.9), hip=(0.50, 0.50, 0.9), knee=(0.70, 0.50, 0.9), ankle=(0.70, 0.80, 0.9))
        rec = record_from_keypoints(kp)
        self.assertEqual(rec["knee_angle"], 90.0); self.assertEqual(rec["back_angle"], 90.0)
        self.assertEqual(self.e.evaluate(rec)["posture_error"], OK)


class TestBaselineKnownFailures(unittest.TestCase):
    """Фіксуємо відомі збої v3 з ПР-7, щоб було видно, що саме виправлено у v4."""
    def test_v3_misses_t08_and_false_alarm_t09(self):
        e = BaselineEngine(); t = {x["id"]: x for x in TESTS}
        self.assertEqual(e.evaluate(t["T-08"])["posture_error"], OK)            # пропуск
        self.assertEqual(e.evaluate(t["T-09"])["action_type"], "voice")          # хибна тривога
        self.assertEqual(e.evaluate(t["T-10"])["posture_error"], BACK)           # лише одна помилка


if __name__ == "__main__":
    unittest.main(verbosity=2)
