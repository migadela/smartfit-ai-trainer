"""Синтетичні дані для прототипу (вправа exercise_id = "присідання").

Дані згенеровано програмно за форматом виходу моделі оцінки пози (MoveNet / BlazePose)
та біомеханічними діапазонами кутів. Реальних відео й реальних користувачів тут немає.
"""
import numpy as np
import pandas as pd

FEATURES = ["knee_angle", "back_angle", "knee_valgus_deg"]
OK, BACK, DEPTH, VALGUS = ("правильно", "скруглення спини",
                           "недостатня глибина присідання", "зведення колін")


def _rows(label, n, knee, back, valgus):
    k = np.linspace(*knee, n)
    b = np.linspace(*back, n)
    v = np.linspace(*valgus, n)
    return [dict(knee_angle=round(a, 1), back_angle=round(c, 1),
                 knee_valgus_deg=round(d, 1), label=label) for a, c, d in zip(k, b, v)]


def train_v3() -> pd.DataFrame:
    """32 записи, як у ПР-6: 10 правильних, 8 скруглення спини, 7 глибина, 7 зведення колін.
    Кути спини: «скруглення» 30-58, норма 75-105 -> між ними лишається прогалина (58-75)."""
    rows = (_rows(OK, 10, (85, 102), (75, 105), (2, 8))
            + _rows(BACK, 8, (85, 102), (30, 58), (2, 8))
            + _rows(DEPTH, 7, (125, 155), (120, 150), (2, 8))
            + _rows(VALGUS, 7, (85, 102), (78, 105), (15, 25)))
    return pd.DataFrame(rows)


def train_v4() -> pd.DataFrame:
    """Розширена вибірка за висновками ПР-7: прикордонні приклади спини 58-74 та
    комбіновані випадки (спина + коліна одночасно). Повертає також багатоміткові ознаки."""
    base = train_v3()
    extra = (_rows(BACK, 6, (88, 100), (60, 74), (2, 8))
             + _rows(OK, 4, (88, 100), (76, 82), (2, 8)))
    df = pd.concat([base, pd.DataFrame(extra)], ignore_index=True)
    df["has_back"] = df["label"] == BACK
    df["has_depth"] = df["label"] == DEPTH
    df["has_valgus"] = df["label"] == VALGUS
    comb = pd.DataFrame(_rows("комбінована", 4, (88, 100), (35, 55), (16, 22)))
    comb["has_back"], comb["has_depth"], comb["has_valgus"] = True, False, True
    return pd.concat([df, comb], ignore_index=True)


# 12 тестових прикладів ПР-7 (T-01 - T-12). expected_label - еталон із ПР-7,
# expected_action - очікувана дія системи за правилами використання (розділ HITL).
TESTS = [
 dict(id="T-01", user="u003", knee_angle=92.4, back_angle=93.7, knee_valgus_deg=4.0, min_conf=0.91, error_streak=0, offset=0,
      expected_label=OK, expected_action="count"),
 dict(id="T-02", user="u001", knee_angle=94.7, back_angle=33.6, knee_valgus_deg=5.0, min_conf=0.88, error_streak=0, offset=0,
      expected_label=BACK, expected_action="voice"),
 dict(id="T-03", user="u003", knee_angle=144.7, back_angle=145.5, knee_valgus_deg=4.0, min_conf=0.90, error_streak=0, offset=0,
      expected_label=DEPTH, expected_action="log"),
 dict(id="T-04", user="u001", knee_angle=98.1, back_angle=90.0, knee_valgus_deg=21.0, min_conf=0.89, error_streak=2, offset=0,
      expected_label=VALGUS, expected_action="voice"),
 dict(id="T-05", user="u002", knee_angle=95.0, back_angle=90.0, knee_valgus_deg=5.0, min_conf=0.48, error_streak=0, offset=32,
      expected_label="невизначено (пауза CV)", expected_action="pause"),
 dict(id="T-06", user="u002", knee_angle=125.6, back_angle=92.0, knee_valgus_deg=5.0, min_conf=0.90, error_streak=0, offset=32,
      expected_label=OK, expected_action="count"),
 dict(id="T-07", user="u003", knee_angle=89.5, back_angle=82.0, knee_valgus_deg=4.0, min_conf=0.85, error_streak=0, offset=0,
      expected_label=OK, expected_action="count"),
 dict(id="T-08", user="u001", knee_angle=94.0, back_angle=69.4, knee_valgus_deg=5.0, min_conf=0.86, error_streak=0, offset=0,
      expected_label=BACK, expected_action="review"),
 dict(id="T-09", user="u003", knee_angle=95.0, back_angle=42.3, knee_valgus_deg=4.0, min_conf=0.67, error_streak=0, offset=0,
      expected_label=OK, expected_action="review"),
 dict(id="T-10", user="u001", knee_angle=96.0, back_angle=37.2, knee_valgus_deg=19.0, min_conf=0.88, error_streak=0, offset=0,
      expected_label=BACK + " + " + VALGUS, expected_action="voice"),
 dict(id="T-11", user="u003", knee_angle=81.2, back_angle=86.0, knee_valgus_deg=5.0, min_conf=0.93, error_streak=0, offset=0,
      expected_label=OK, expected_action="count"),
 dict(id="T-12", user="u002", knee_angle=100.0, back_angle=88.0, knee_valgus_deg=5.0, min_conf=0.54, error_streak=0, offset=0,
      expected_label="невизначено (пауза CV)", expected_action="pause"),
]


def heldout(n=90, seed=7) -> pd.DataFrame:
    """Окремий синтетичний набір (інше зерно, шум +-3 градуси) для перевірки поза 12 тестами.
    Еталон: кут спини <75 вважається помилкою (як у ПР-7)."""
    rng = np.random.default_rng(seed)
    rows = []

    def add(kind, k, b, v):
        rows.append(dict(kind=kind, knee_angle=k + rng.normal(0, 3), back_angle=b + rng.normal(0, 3),
                         knee_valgus_deg=max(0.0, v + rng.normal(0, 2)),
                         min_conf=float(rng.uniform(0.5, 0.95)), error_streak=0, offset=0))
    for _ in range(30): add("ok", rng.uniform(85, 102), rng.uniform(78, 105), rng.uniform(2, 8))
    for _ in range(30): add("back", rng.uniform(85, 102), rng.uniform(30, 72), rng.uniform(2, 8))
    for _ in range(15): add("valgus", rng.uniform(85, 102), rng.uniform(78, 105), rng.uniform(16, 25))
    for _ in range(15): add("depth", rng.uniform(125, 155), rng.uniform(120, 150), rng.uniform(2, 8))
    return pd.DataFrame(rows)
