"""Формує фінальний PDF-звіт report/SmartFit_AI_Trainer_final_report.pdf (HTML -> PDF через Chromium)."""
import base64, os
import pandas as pd
from playwright.sync_api import sync_playwright

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
v3 = pd.read_csv(os.path.join(ROOT, "results", "tests_v3.csv"))
v4 = pd.read_csv(os.path.join(ROOT, "results", "tests_v4.csv"))
img = base64.b64encode(open(os.path.join(ROOT, "docs", "architecture.png"), "rb").read()).decode()
ACT = dict(count="зарахувати", voice="голос", log="у звіт", review="перевірка", pause="пауза CV")


def mark(ok): return '<span class="ok">✓</span>' if ok else '<span class="bad">✗</span>'


rows = ""
for a, b in zip(v3.itertuples(), v4.itertuples()):
    rows += (f"<tr><td class='nw'><b>{a.id}</b></td><td>{a.user}</td><td>{a.back}°</td><td>{a.conf}</td><td>{a.expected_label}</td>"
             f"<td>{a.got_label}<br><small>{ACT[a.got_action]}</small> {mark(a.action_ok)}</td>"
             f"<td>{b.got_label}<br><small>{ACT[b.got_action]}</small> {mark(b.action_ok)}</td></tr>")

html = f"""<!doctype html><html lang="uk"><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 16mm 15mm 16mm 15mm; }}
@page wide {{ size: A4 landscape; margin: 10mm; }}
.wide {{ page: wide; break-before: page; break-after: page; }}
.wide img {{ width: 100%; }}
td.nw {{ white-space: nowrap; }}
body {{ font-family: Carlito, sans-serif; font-size: 10.5pt; color: #111; line-height: 1.38; }}
h1 {{ font-size: 19pt; color: #1e3a8a; margin: 0 0 2pt; }} h2 {{ font-size: 13pt; color: #1d4ed8; margin: 14pt 0 4pt; border-bottom: 1px solid #cbd5e1; padding-bottom: 2pt; }}
.sub {{ color: #475569; margin-bottom: 8pt; }}
table {{ border-collapse: collapse; width: 100%; margin: 4pt 0 6pt; font-size: 9.2pt; page-break-inside: auto; }}
th {{ background: #1e3a8a; color: #fff; text-align: left; padding: 3pt 5pt; }} td {{ border: 1px solid #94a3b8; padding: 3pt 5pt; vertical-align: top; }}
tr {{ page-break-inside: avoid; }} tr:nth-child(even) td {{ background: #f1f5f9; }}
.ok {{ color: #15803d; font-weight: bold; }} .bad {{ color: #b91c1c; font-weight: bold; }}
.box {{ border: 1px solid #94a3b8; background: #f8fafc; padding: 6pt 9pt; margin: 6pt 0; }}
img {{ width: 100%; }} ul {{ margin: 3pt 0 3pt 14pt; padding: 0; }} li {{ margin-bottom: 2pt; }} small {{ color: #475569; }}
</style></head><body>
<h1>SmartFit AI Trainer: фінальний звіт проєкту</h1>
<div class="sub">Вікторія Зінченко, група Б2F201ДОН23 · Інтеграція результатів ПР-1–ПР-7</div>

<h2>1. Проблема, користувачі, рішення</h2>
<p><b>Проблема.</b> Під час тренувань удома без тренера люди не бачать техніку збоку й припускаються травмонебезпечних помилок (округлення попереку, зведення колін, розгойдування корпусу). Безкоштовні застосунки статичні, персональний тренер дорогий.</p>
<p><b>Користувачі.</b> Спортсмен (тренується вдома чи на майданчику, зокрема початківці й люди з травмами) та спортивний експерт (верифікує спірні випадки й розмічає еталони).</p>
<p><b>Рішення.</b> Мобільний застосунок з ШІ-тренером: за відео зі смартфона оцінює техніку, лічить повторення, стежить за пульсом зі смарт-годинника та реагує голосовою підказкою, паузою або позначкою «потребує перевірки». Відео обробляється на пристрої й не зберігається.</p>
<p><b>Роль ШІ.</b> Компонент 3 (AI Engine): оцінка пози → кути суглобів → класифікація техніки (ML-детектори й правила безпеки). Рішення про дію ухвалює Компонент 4, а за здоров'я і спірні випадки відповідає людина.</p>

<div class="wide"><h2>2. Фінальна архітектура</h2>
<img src="data:image/png;base64,{img}">
<p>Потік: користувачі → компоненти → дані → компонент ШІ → рішення → результат. Пульс і скарги голосом (DP-05, DP-06) мають пріоритет над візуальним висновком ШІ.</p></div>

<h2>3. Узгодженість ПР-1–ПР-7: головні виправлення</h2>
<table><tr><th>Суперечність</th><th>Рішення</th></tr>
<tr><td>У PDF ПР-7 розділи 3–5 продубльовано з різними числами (межова зона спини 58–74° і 58–72°; різні умови T-08)</td><td>Взято версію, що збігається з таблицею 12 тестів і метриками; межі 75° / 58° узгоджено з даними ПР-6; дублікат прибрати з PDF</td></tr>
<tr><td>ПР-5: один поріг впевненості 0.65; ПР-7: три рівні (0.65 / 0.80)</td><td>Діє матриця довіри ПР-7</td></tr>
<tr><td>ПР-5: оцінка за відхиленням кута «> 15°»; ПР-6: дерево рішень за абсолютними кутами</td><td>Гібрид: ML-детектори й жорстке правило за кутом спини</td></tr>
<tr><td>Код у PDF ПР-6 неповний (не визначені X_train_df, FEATURE_COLS)</td><td>Замінено робочим кодом із тестами в репозиторії</td></tr>
<tr><td>Назви полів: set / set_no, weight_kg, calibration_of set_deg</td><td>Єдині: set_no, user_weight_kg, equipment_weight_kg, offset</td></tr>
<tr><td>Модель оцінки пози є в ПР-5, але відсутня в прототипі ПР-6</td><td>Залишено в архітектурі; у прототипі кути змодельовано (див. обмеження)</td></tr></table>
<p>Повний перелік: <code>docs/consistency_check.md</code> у репозиторії.</p>

<h2>4. Прототип і результати тестування</h2>
<p>Прототип (Python, scikit-learn) реалізує Компонент 3 для вправи «присідання»: перевірка якості (DP-02), оцінка техніки (DP-03), вибір дії (DP-04), калібрування за профілем (DP-11). Дані синтетичні: 32 навчальні записи (як у ПР-6) і 12 тестів ПР-7. Версія v3 є прототипом ПР-6, v4 є фінальною з виправленнями за ПР-7: трирівневі пороги довіри, правило «кут спини &lt; 75° не може бути правильним», багатоміткова оцінка, перевірка ракурсу камери.</p>
<table><tr><th>Показник (12 тестів ПР-7)</th><th>v3 (ПР-6)</th><th>v4 (фінальна)</th></tr>
<tr><td>Точність класифікації (збіг мітки)</td><td>75,0% (9/12)</td><td>91,7% (11/12)</td></tr>
<tr><td>Коректна дія системи</td><td>83,3% (10/12)</td><td>100% (12/12)</td></tr>
<tr><td>Повнота виявлення помилок спини (T-02, T-08, T-10)</td><td>66,7% (2/3)</td><td>100% (3/3)</td></tr>
<tr><td>Точність спрацювань на скруглення спини</td><td>66,7% (2/3)</td><td>75,0% (3/4)</td></tr>
<tr><td>Хибні миттєві голосові тривоги</td><td>1 (T-09)</td><td>0</td></tr></table>
<table><tr><th>ID</th><th>Профіль</th><th>Кут спини</th><th>conf</th><th>Еталон</th><th>v3</th><th>v4</th></tr>{rows}</table>
<div class="box"><b>Як читати результат.</b> Виправлення v4 розроблено за помилками цих самих 12 тестів, тому 100% коректних дій не є незалежною валідацією. T-09 (впевненість 0.67) у v4 свідомо передається на перевірку людині, тому мітка відрізняється від еталона. На окремому синтетичному наборі (90 випадків, інше зерно, шум ±3°) з 14 випадків скруглення спини при впевненості ≥ 0.80 v3 виявила 85,7%, v4 виявила 100%, але еталон цього набору збігається з порогом 75°, закладеним у правила. Це перевірка внутрішньої узгодженості, а не доказ роботи на реальних користувачах.</div>

<h2>5. Правила використання компонента (ПР-7)</h2>
<table><tr><th>Умова</th><th>Рівень автономності</th><th>Дія</th></tr>
<tr><td>conf ≥ 0.80, ракурс валідний, немає тривоги за пульсом чи болем</td><td>AI decides, human can override</td><td>Рахунок повторення або підказка</td></tr>
<tr><td>0.65 ≤ conf &lt; 0.80, або кут спини 58–74°, або кнопка «Помилки не було»</td><td>Людина вирішує, ШІ допомагає</td><td>Позначка «потребує перевірки» без миттєвого голосу; експерт верифікує знеособлений 3D-скелет</td></tr>
<tr><td>conf &lt; 0.65, поганий ракурс, тривога за пульсом чи болем</td><td>Відмова від рішення ШІ</td><td>Пауза CV або автопауза, резервні правила безпеки, запис в аудит</td></tr></table>

<h2>6. Обмеження та подальший розвиток</h2>
<p><b>Обмеження поточної версії:</b></p>
<ul><li>Немає реальної моделі оцінки пози й реальних відео: кути синтетичні; одна вправа та три умовні профілі.</li>
<li>Лише 2D-координати: чутливість до ракурсу; поріг ракурсу (0.55) є припущенням.</li>
<li>Пороги кутів і впевненості не перевірені фахівцями; упередженість за віком, статурою й зростом не перевірялась на реальних групах.</li>
<li>Логіку пульсу й скарг (DP-05, DP-06) спроєктовано, але не реалізовано в прототипі; мобільного застосунку немає.</li></ul>
<p><b>Наступні кроки:</b> підключити MoveNet / BlazePose і перевірити на реальних відео; зібрати збалансований набір за згодою користувачів і вимірювати точність по групах; погодити пороги з тренером або фізіотерапевтом; реалізувати DP-05, DP-06 та обережний режим без медичних даних; провести пілот.</p>

<h2>7. Репозиторій</h2>
<p><code>README.md</code> · <code>docs/</code> (схема, DP, узгодженість) · <code>src/smartfit/</code> (код) · <code>tests/</code> · <code>results/</code> (CSV) · <code>report/</code> (цей PDF). Запуск: <code>pip install -r requirements.txt</code>, <code>python tests/test_engine.py</code>, <code>python scripts/run_evaluation.py</code>.</p>
</body></html>"""
out = os.path.join(ROOT, "report", "SmartFit_AI_Trainer_final_report.pdf")
open(os.path.join(ROOT, "report", "report.html"), "w", encoding="utf-8").write(html)
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page()
    pg.set_content(html, wait_until="load"); pg.pdf(path=out, format="A4", print_background=True, prefer_css_page_size=True); b.close()
print(out)
