"""Reviewer 2, point 3: for every variant and class, report the Dice (and HD95) mean over the patients for whom
the value is defined for that variant, its patient count, and the paired change over the patients for whom it is
defined both for the base segmenter and for the variant, with that count.  Reads saved per-case files only and
checks that both quantities agree with the saved summaries used in the manuscript.

    python r23_dice_patient_sets.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs_slide"
CL = ["netc", "snfh", "et", "rc"]
result = {}
for cohort, csv, summary in (("dev", "A6_DICE_HD95_dev.csv", "A7_DICE_HD95_SUMMARY_dev.json"),
                             ("reserved", "H155_DICE_HD95.csv", "H155_RESULTS_DICE_HD95.json")):
    df = pd.read_csv(OUT / csv)
    saved = json.loads((OUT / summary).read_text())
    result[cohort] = {}
    for col in ("dice", "hd95"):
        t = df.groupby(["patient", "variant", "cls"])[col].mean().unstack(["variant", "cls"])
        block = {}
        for v in ("baseline", "P2_typed", "P2_mono", "P0_typed", "P0_mono", "oracle_relabel"):
            block[v] = {}
            for c in CL + ["mean_foreground"]:
                if c == "mean_foreground":
                    x = pd.concat([t[(v, k)] for k in CL], axis=1).mean(axis=1)
                    b = pd.concat([t[("baseline", k)] for k in CL], axis=1).mean(axis=1)
                else:
                    x, b = t[(v, c)], t[("baseline", c)]
                both = x.notna() & b.notna()
                e = {"mean": float(x.dropna().mean()), "n": int(x.notna().sum()),
                     "difference_of_means_vs_baseline": float(x.dropna().mean() - b.dropna().mean()),
                     "paired_change": float((x - b)[both].mean()), "n_paired": int(both.sum()),
                     "gained_definition": int((x.notna() & b.isna()).sum()), "lost_definition": int((b.notna() & x.isna()).sum())}
                s = saved[col][v][c]
                assert abs(s["mean"] - e["mean"]) < 1e-9, (cohort, col, v, c, "mean")
                if v != "baseline":
                    assert abs(s["delta_vs_baseline"][0] - e["paired_change"]) < 1e-9, (cohort, col, v, c, "paired")
                    e["paired_change_ci"] = s["delta_vs_baseline"][1:]
                block[v][c] = e
        result[cohort][col] = block
(OUT / "R23_DICE_PATIENT_SETS.json").write_text(json.dumps(result, indent=1))
for cohort in result:
    print("=====", cohort, "(Dice)")
    for v in ("baseline", "P2_typed", "P2_mono", "oracle_relabel"):
        for c in CL + ["mean_foreground"]:
            e = result[cohort]["dice"][v][c]
            flag = "  <-- differ" if v != "baseline" and abs(e["difference_of_means_vs_baseline"] - e["paired_change"]) > 5e-4 else ""
            print(f"  {v:15s} {c:15s} mean {e['mean']:.4f} (n={e['n']:3d})  diff of means {e['difference_of_means_vs_baseline']:+.4f}  "
                  f"paired {e['paired_change']:+.4f} (n={e['n_paired']:3d}){flag}")
