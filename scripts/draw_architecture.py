"""Малює docs/architecture.png: користувачі -> компоненти -> дані -> ШІ -> рішення -> результат."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "Carlito"
fig, ax = plt.subplots(figsize=(19, 10), dpi=170)
ax.set_xlim(0, 210); ax.set_ylim(0, 108); ax.axis("off")
C = dict(user=("#eff6ff", "#2563eb"), data=("#f1f5f9", "#64748b"), comp=("#fffbeb", "#d97706"),
         ai=("#fff1e6", "#ea580c"), rule=("#fef2f2", "#dc2626"), out=("#f0fdf4", "#16a34a"), store=("#f5f3ff", "#7c3aed"))


def box(x, y, w, h, title, body="", kind="comp", fs=10.8, lw=1.6, tl=1):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.4", fc=fc, ec=ec, lw=lw))
    if body:
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=fs, fontweight="bold", color="#111", linespacing=1.25)
        ax.text(x + w / 2, y + h - 2.6 - 3.5 * tl, body, ha="center", va="top", fontsize=fs - 1.8, color="#222", linespacing=1.4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color="#111", linespacing=1.3)


def line(pts, label="", color="#475569", lp=0, off=(0, 0), fs=9):
    """Ламана зі стрілкою на кінці; lp - індекс сегмента, де підпис."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.8, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=16, lw=1.8, color=color, shrinkA=0, shrinkB=0))
    if label:
        a, b = pts[lp], pts[lp + 1]
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], label, ha="center", va="center", fontsize=fs, color=color,
                bbox=dict(fc="white", ec="none", pad=1.5))


for x, w, t in [(1, 30, "КОРИСТУВАЧІ І ДЖЕРЕЛА"), (40, 30, "ЗБІР ДАНИХ"), (80, 38, "ШІ"), (128, 38, "РІШЕННЯ"), (176, 32, "РЕЗУЛЬТАТ ДЛЯ КОРИСТУВАЧА")]:
    ax.text(x + w / 2, 106, t, ha="center", fontsize=12, fontweight="bold", color="#334155")

# користувачі й джерела
box(1, 84, 30, 14, "Користувач (спортсмен)", "запускає ШІ-режим,\nнатискає «Помилки не було» (DP-09)", kind="user", tl=1)
box(1, 66, 30, 13, "Камера та мікрофон", "video_frame, voice_query", kind="data")
box(1, 50, 30, 13, "Смарт-годинник", "heart_rate_bpm\n(Health Connect / Apple Health)", kind="data")
box(1, 4, 30, 15, "Спортивний експерт", "перевіряє спірні випадки", kind="user")
# збір даних
box(40, 50, 30, 32, "Компонент 2:\nЗахоплення й\nпопередня обробка", "кадр 256×256,\nперевірка світла й ракурсу,\nфільтр шуму пульсу", kind="comp", tl=3)
# ШІ
box(80, 44, 38, 42, "Компонент 3: Модуль ШІ (AI Engine)",
    "1) Оцінка пози (MoveNet / BlazePose,\n    на пристрої) → joint_keypoints\n\n2) Геометрія: кути коліна й спини,\n    автомат фаз → reps_done\n\n3) Класифікація техніки (v4):\n    ML-детектори + правила безпеки,\n    багатоміткова оцінка\n    → posture_error, confidence", kind="ai", lw=2.4)
box(80, 20, 38, 16, "Сховище профілів і каталог вправ", "age, user_weight_kg, height_cm, injuries,\nexercise_id; калібрування offset (DP-11)", kind="store", tl=1, fs=10.4)
# рішення
box(128, 44, 38, 44, "Компонент 4: Правила безпеки\nта тригери", "DP-02  якість кадру: conf ≥ 0.65\nDP-03  оцінка техніки, рівні довіри:\n           ≥ 0.80 авто · 0.65–0.79 перевірка\nDP-04  голос: критична помилка\n           або 3 помилки поспіль\nDP-05  пульс вище межі > 15 с → пауза\nDP-06  скарга «болить…» → пауза", kind="rule", tl=2)
box(128, 20, 38, 16, "Сховище логів сесій та аудиту", "posture_error, reps_done,\nподії, прийняті рішення", kind="store", tl=1, fs=10.4)
box(128, 3, 38, 12, "Компонент 6: Аналітика та звіти", kind="comp", fs=10.4)
# результат
box(176, 44, 32, 44, "Компонент 1:\nІнтерфейс і контролер\nсесії",
    "• голосова підказка\n   «Випрями спину»\n• рахунок повторень\n• автопауза й порада\n   звернутися до лікаря\n• позначка «потребує\n   перевірки»", kind="out", tl=3)
box(176, 3, 32, 12, "Звіт сесії і рекомендації", kind="out", fs=10.4)

# потоки даних
line([(31, 72), (40, 72)], "кадри, голос", off=(0, 2.6))
line([(31, 57), (40, 57)], "пульс", off=(0, 2.6))
line([(70, 66), (80, 66)], "video_frame", off=(0, 2.6), fs=8.6)
line([(55, 82), (55, 93), (147, 93), (147, 88)], "пульс, голос (DP-05, DP-06)", color="#dc2626", lp=1, off=(0, 2.4))
line([(118, 66), (128, 66)], "кути, posture_error,\nconfidence", color="#ea580c", off=(0, 4.8), fs=8.6)
line([(166, 66), (176, 66)], "дія", color="#16a34a", off=(0, 2.6))
line([(99, 36), (99, 44)], "", color="#7c3aed")
ax.text(112, 40, "антропометрія,\nтравми, offset", fontsize=8.6, color="#7c3aed", ha="left", va="center")
line([(147, 44), (147, 36)], "події", color="#7c3aed", off=(8, 0))
line([(147, 20), (147, 15)], "", color="#7c3aed")
line([(166, 9), (176, 9)], "звіт", color="#16a34a", off=(0, 2.6))
line([(187, 88), (187, 100), (16, 100), (16, 98)], "результат і підказки користувачу", color="#16a34a", lp=1, off=(0, 2.4))
line([(128, 11), (31, 11)], "знеособлений 3D-скелет", color="#2563eb", off=(0, 2.6))
line([(31, 7), (128, 7)], "вердикт експерта (донавчання моделі)", color="#2563eb", off=(0, -2.4))
ax.text(105, 0.3, "Нумерація компонентів збережена з ПР-4 (Компонент 5 у ПР-5–7 не використовується). Відео обробляється на пристрої й не зберігається.",
        ha="center", fontsize=9.2, style="italic", color="#475569")
out = os.path.join(os.path.dirname(__file__), "..", "docs", "architecture.png")
plt.savefig(out, bbox_inches="tight", facecolor="white")
