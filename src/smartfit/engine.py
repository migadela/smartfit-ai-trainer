"""Компонент 3 (AI Engine): оцінка техніки присідання за кутами суглобів.

Дві версії:
  * BaselineEngine (v3) - прототип із ПР-6: одне DecisionTreeClassifier, поріг впевненості 0.65.
  * EngineV4 - фінальна версія з урахуванням ПР-7: трирівневі пороги впевненості,
    багатоміткове виявлення помилок, жорстке правило безпеки для кута спини,
    перевірка ракурсу камери.
Рішення про голосову підказку приймає Компонент 4 (правила безпеки), тому тут повертається
лише тип дії (action_type), а текст підказки формує інтерфейс.
"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from .data import FEATURES, OK, BACK, DEPTH, VALGUS, train_v3, train_v4

# --- пороги (див. docs/decision_points.md) ---
CONF_REJECT = 0.65        # DP-02: нижче - результат відхиляється
CONF_AUTO = 0.80          # від цього рівня - автоматичне рішення
BACK_NORM_MIN = 75.0      # кут спини нижче - скруглення (норма 75-105)
BACK_CRITICAL = 58.0      # нижче - критична помилка (миттєва підказка)
STREAK_VOICE = 3          # DP-04: підказка на 3-й помилці поспіль
FRONTAL_RATIO_MAX = 0.55  # відношення ширини плечей до довжини тулуба; ПРИПУЩЕННЯ, потребує калібрування
CRITICAL = {BACK}
PAUSE_LABEL = "невизначено (пауза CV)"


def calculate_angle(a, b, c):
    """Кут у точці b між променями b->a та b->c, градуси."""
    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=float)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=float)
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return round(float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))), 1)


def record_from_keypoints(keypoints, knee_valgus_deg=0.0, error_streak=0, offset=0.0):
    """keypoints: {'shoulder','hip','knee','ankle'} -> (x, y, conf)."""
    return dict(
        knee_angle=calculate_angle(keypoints["hip"], keypoints["knee"], keypoints["ankle"]),
        back_angle=calculate_angle(keypoints["shoulder"], keypoints["hip"], keypoints["knee"]),
        knee_valgus_deg=knee_valgus_deg,
        min_conf=round(min(p[2] for p in keypoints.values()), 2),
        error_streak=error_streak, offset=offset)


class BaselineEngine:
    """ПР-6 / v3: одне дерево рішень, один поріг впевненості."""

    def __init__(self):
        df = train_v3()
        self.clf = DecisionTreeClassifier(max_depth=4, random_state=42).fit(df[FEATURES], df["label"])

    def evaluate(self, r):
        if r["min_conf"] < CONF_REJECT:
            return dict(posture_error=PAUSE_LABEL, errors=[], rep_counted=0, action_type="pause", review=False)
        x = pd.DataFrame([[r["knee_angle"] - r.get("offset", 0), r["back_angle"], r["knee_valgus_deg"]]], columns=FEATURES)
        label = self.clf.predict(x)[0]
        if label == OK:
            return dict(posture_error=label, errors=[], rep_counted=1, action_type="count", review=False)
        voice = label in CRITICAL or r.get("error_streak", 0) + 1 >= STREAK_VOICE
        return dict(posture_error=label, errors=[label], rep_counted=0,
                    action_type="voice" if voice else "log", review=False)


class EngineV4:
    """Фінальна версія: гібрид (ML-детектори + детерміновані правила безпеки)."""

    def __init__(self):
        df = train_v4()
        self.det = {}
        for name, col in [(BACK, "has_back"), (DEPTH, "has_depth"), (VALGUS, "has_valgus")]:
            self.det[name] = DecisionTreeClassifier(max_depth=3, random_state=42).fit(df[FEATURES], df[col])

    def evaluate(self, r):
        conf = r["min_conf"]
        # DP-02: якість кадру
        if conf < CONF_REJECT:
            return dict(posture_error=PAUSE_LABEL, errors=[], rep_counted=0, action_type="pause", review=False,
                        hint="Покращте освітлення або відійдіть далі від камери")
        if r.get("shoulder_ratio", 0.0) > FRONTAL_RATIO_MAX:
            return dict(posture_error=PAUSE_LABEL, errors=[], rep_counted=0, action_type="pause", review=False,
                        hint="Поверніться боком до камери (кут близько 45-90 градусів)")
        # DP-03: багатоміткова оцінка техніки
        knee = r["knee_angle"] - r.get("offset", 0)
        x = pd.DataFrame([[knee, r["back_angle"], r["knee_valgus_deg"]]], columns=FEATURES)
        errors = [n for n, m in self.det.items() if bool(m.predict(x)[0])]
        if r["back_angle"] < BACK_NORM_MIN and BACK not in errors:   # правило безпеки над моделлю
            errors.insert(0, BACK)
        errors.sort(key=lambda e: e != BACK)                          # спина завжди першою
        label = " + ".join(errors) if errors else OK
        grey = BACK in errors and r["back_angle"] >= BACK_CRITICAL    # межова зона 58-74
        # трирівнева довіра (ПР-7)
        if conf < CONF_AUTO:
            return dict(posture_error=label, errors=errors, rep_counted=0, action_type="review", review=True)
        if not errors:
            return dict(posture_error=OK, errors=[], rep_counted=1, action_type="count", review=False)
        if grey and len(errors) == 1:
            return dict(posture_error=label, errors=errors, rep_counted=0, action_type="review", review=True)
        voice = (BACK in errors and r["back_angle"] < BACK_CRITICAL) or r.get("error_streak", 0) + 1 >= STREAK_VOICE
        return dict(posture_error=label, errors=errors, rep_counted=0, action_type="voice" if voice else "log", review=False)
