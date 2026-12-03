"""Запуск оцінювання: 12 тестів ПР-7 (v3 і v4) + окремий синтетичний набір. Результати -> results/."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from smartfit.data import TESTS, heldout, BACK
from smartfit.engine import BaselineEngine, EngineV4

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def run(engine, name):
    rows = []
    for t in TESTS:
        res = engine.evaluate(t)
        rows.append(dict(id=t["id"], user=t["user"], knee=t["knee_angle"], back=t["back_angle"], valgus=t["knee_valgus_deg"],
                         conf=t["min_conf"], expected_label=t["expected_label"], got_label=res["posture_error"],
                         expected_action=t["expected_action"], got_action=res["action_type"],
                         label_ok=res["posture_error"] == t["expected_label"], action_ok=res["action_type"] == t["expected_action"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"tests_{name}.csv"), index=False)
    return df


def metrics(df):
    crit = ["T-02", "T-08", "T-10"]   # реальні критичні помилки спини
    flagged = df[df.id.isin(crit)].got_label.str.contains(BACK)
    back_flagged = df[df.got_label.str.contains(BACK)]       # усі випадки, де система побачила скруглення спини
    prec = back_flagged.id.isin(crit).mean() if len(back_flagged) else float("nan")
    return dict(label_acc=df.label_ok.mean(), action_acc=df.action_ok.mean(),
                crit_recall=flagged.mean(), crit_precision=prec,
                false_voice=int(((df.expected_action != "voice") & (df.got_action == "voice")).sum()))


def heldout_eval(engine):
    h = heldout()
    h["res"] = [engine.evaluate(r) for r in h.to_dict("records")]
    h["action"] = [x["action_type"] for x in h.res]
    h["flag_back"] = [BACK in x["errors"] for x in h.res]
    live = h[h.min_conf >= 0.80]        # випадки, де працює автоматичне рішення
    back_live = live[live.kind == "back"]
    ok_live = live[live.kind == "ok"]
    return dict(n=len(h), auto=len(live), back_n=len(back_live), back_recall=back_live.flag_back.mean(),
                ok_n=len(ok_live), false_voice=int((ok_live.action == "voice").sum()),
                false_back=int(ok_live.flag_back.sum()))


if __name__ == "__main__":
    b, v = BaselineEngine(), EngineV4()
    db, dv = run(b, "v3"), run(v, "v4")
    mb, mv, hb, hv = metrics(db), metrics(dv), heldout_eval(b), heldout_eval(v)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(db[["id", "back", "conf", "expected_label", "got_label", "got_action", "label_ok", "action_ok"]].to_string(index=False))
    print(); print(dv[["id", "back", "conf", "expected_label", "got_label", "got_action", "label_ok", "action_ok"]].to_string(index=False))
    print("\nv3 12 tests:", mb); print("v4 12 tests:", mv); print("v3 heldout:", hb); print("v4 heldout:", hv)
    pd.DataFrame([dict(version="v3", **mb, **{"h_" + k: x for k, x in hb.items()}),
                  dict(version="v4", **mv, **{"h_" + k: x for k, x in hv.items()})]).to_csv(os.path.join(OUT, "summary.csv"), index=False)
