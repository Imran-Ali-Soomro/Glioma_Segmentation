"""Round 2, amendment A4: before/after comparison of every reserved-cohort number (140 versus 155 cases), the
pre-specified stop criteria H1 to H3, and the updated cohort reconciliation file.  Reads saved outputs only.

    python stage1_compare.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); from mriseg_paths import P as _P, CODE as _CODE  # noqa: E402
REPO = _P(r"")
R2 = REPO / "Paper1_Revision2"


def J(variant, name):
    return json.loads((HERE / ("outputs_slide" if variant == "slide" else "outputs") / f"{name}.json").read_text())


rows = []


def add(variant, item, old, new):
    rows.append({"variant": variant, "item": item, "cases140": old, "cases155": new})


for variant in ("slide", "tiled"):
    O, N = J(variant, "H_RESULTS_UTILITY"), J(variant, "H155_RESULTS_UTILITY")
    C = J(variant, "H_check6_RESULTS_UTILITY")          # same 140 cases; adds the authorization metrics
    add(variant, "patients defined (P2)", O["n_patients_defined"]["P2"], N["n_patients_defined"]["P2"])
    add(variant, "cases", O["n_cases"] if variant == "slide" else O["n_cases"], N["n_cases"])
    for f in range(5):
        add(variant, f"candidate regions, network {f}", O["n_regions_per_network"][str(f)], N["n_regions_per_network"][str(f)])
    for p in ("P2", "P1", "P0"):
        for k in ("T_mean_util_ci", "M_mean_util_ci", "paired_diff_T_minus_M", "paired_diff_T_minus_M_at_typed_coverage"):
            add(variant, f"{p} {k} [mean, low, high]", O[p][k], N[p][k])
        add(variant, f"{p} monolithic utility at typed coverage", O[p]["mean_util_M_at_typed_coverage"], N[p]["mean_util_M_at_typed_coverage"])
        add(variant, f"{p} patients with typed higher", O[p]["T_higher_patients"], N[p]["T_higher_patients"])
        for f in range(5):
            add(variant, f"{p} network {f} typed minus monolithic", O[p]["per_network"][str(f)]["diff"], N[p]["per_network"][str(f)]["diff"])
        for a in ("T", "M"):
            for k in ("acted", "beneficial", "harmful"):
                add(variant, f"{p} {a} mean edits {k}", O[p]["counts_mean_over_networks"][a][k], N[p]["counts_mean_over_networks"][a][k])
            for k in ("auroc", "brier"):
                add(variant, f"{p} {a} authorization {k} (mean of networks)", C[p]["authorization"][a][k]["mean"], N[p]["authorization"][a][k]["mean"])
    OD, ND = J(variant, "H_RESULTS_DICE_HD95"), J(variant, "H155_RESULTS_DICE_HD95")
    for col in ("dice", "hd95"):
        for v in OD[col]:
            for c in OD[col][v]:
                add(variant, f"{col} {v} {c} mean", OD[col][v][c]["mean"], ND[col][v][c]["mean"])
                add(variant, f"{col} {v} {c} patients", OD[col][v][c]["n_patients"], ND[col][v][c]["n_patients"])
                if "delta_vs_baseline" in OD[col][v][c]:
                    add(variant, f"{col} {v} {c} paired change [mean, low, high]", OD[col][v][c]["delta_vs_baseline"], ND[col][v][c]["delta_vs_baseline"])
    for key in OD["typed_minus_mono"]:
        for c in OD["typed_minus_mono"][key]:
            add(variant, f"{key} {c} [mean, low, high]", OD["typed_minus_mono"][key][c], ND["typed_minus_mono"][key][c])
    for col in ("vol_err", "abs_vol_err"):
        for v in OD["volume_error_ml"][col]:
            for c in OD["volume_error_ml"][col][v]:
                add(variant, f"volume {col} {v} {c} (ml)", OD["volume_error_ml"][col][v][c], ND["volume_error_ml"][col][v][c])

# ---------------- pre-specified stop criteria (primary, sliding window, P2)
N, ND = J("slide", "H155_RESULTS_UTILITY")["P2"], J("slide", "H155_RESULTS_DICE_HD95")
excl = lambda ci: ci[1] > 0 or ci[2] < 0
stop = {
    "H1_either_mean_utility_interval_entirely_above_zero": bool(N["T_mean_util_ci"][1] > 0 or N["M_mean_util_ci"][1] > 0),
    "H2_typed_minus_mono_interval_excludes_zero": bool(excl(N["paired_diff_T_minus_M"])),
    "H3_mean_foreground_dice_change_interval_entirely_above_zero": bool(any(ND["dice"][v]["mean_foreground"]["delta_vs_baseline"][1] > 0 for v in ("P2_typed", "P2_mono"))),
}
(HERE / "outputs_slide" / "STAGE1_COMPARISON.json").write_text(json.dumps({"stop_criteria": stop, "rows": rows}, indent=1))

# ---------------- cohort reconciliation
assign = json.loads((REPO / "split_v2" / "PATIENT_ASSIGNMENT.json").read_text())
held, dev = set(assign["held_out_patients"]), set(assign["dev_pool_patients"])
labelled, unlabelled = set(), set()
for pdir in sorted((REPO / "data" / "raw").iterdir()):
    for tdir in sorted(p for p in pdir.iterdir() if p.is_dir()):
        (labelled if any("tumorMask" in f.name for f in tdir.iterdir()) else unlabelled).add(f"{pdir.name}_{tdir.name}")
pid = lambda c: c.split("_Timepoint")[0]
old_pre = {p.name[:-4] for p in (REPO / "nnUNet_data/nnUNet_preprocessed/Dataset001_MUGliomaPost/nnUNetPlans_3d_fullres").glob("*.pkl")}
new_pre = {p.name[:-4] for p in (R2 / "stage1_data" / "preprocessed").glob("*.pkl")}
dev_used = {p.stem for f in range(5) for p in (HERE / "outputs_slide" / "dev" / f"fold{f}" / "masks").glob("*.npz")}
res_used = {p.stem for p in (HERE / "outputs_slide" / "heldout155" / "fold0" / "masks").glob("*.npz")}
dev_regs = {c: 0 for c in dev_used}
for f in range(5):
    for r in json.loads((HERE / "outputs_slide" / "dev" / f"fold{f}" / "regions.json").read_text()):
        dev_regs[r["case"]] += 1
res_regs = {v: {f"network{f}": len(json.loads((HERE / d / "heldout155" / f"fold{f}" / "regions.json").read_text())) for f in range(5)}
            for v, d in (("sliding_window", "outputs_slide"), ("tiled", "outputs"))}
res_pat_with_regions = len({r["patient"] for f in range(5) for r in json.loads((HERE / "outputs_slide" / "heldout155" / f"fold{f}" / "regions.json").read_text())})
assert res_used == {c for c in labelled if pid(c) in held} == {c for c in (old_pre | new_pre) if pid(c) in held}
assert dev_used == {c for c in labelled if pid(c) in dev}
recon = {
    "source": "MU-Glioma-Post, TCIA version 1 (updated 2025-03-21); counts taken from the local copy of the release",
    "patients": len(held | dev), "timepoint_folders_in_release": len(labelled) + len(unlabelled),
    "timepoints_with_label": len(labelled), "timepoints_without_label_file": sorted(unlabelled),
    "development": {"patients": len(dev), "labelled_timepoints": len(dev_used), "analysed": len(dev_used),
                    "timepoints_without_candidate_region": sum(1 for v in dev_regs.values() if v == 0),
                    "candidate_regions_sliding_window": sum(dev_regs.values())},
    "reserved": {"patients": len(held), "labelled_timepoints": len({c for c in labelled if pid(c) in held}), "analysed": len(res_used),
                 "patients_with_a_candidate_region": res_pat_with_regions,
                 "converted_in_round_1": len({c for c in old_pre if pid(c) in held}),
                 "converted_in_round_2": sorted(new_pre),
                 "note": "the round-2 time points were absent from the round-1 network inputs because the conversion script excluded the cases of a "
                         "superseded case-level test list; they were converted, checked and evaluated under amendment A4",
                 "candidate_regions_per_network": res_regs, "labelled_but_not_analysed": []},
    "total_analysed": len(dev_used) + len(res_used),
    "total_labelled_not_analysed": len(labelled) - len(dev_used) - len(res_used),
}
assert recon["total_labelled_not_analysed"] == 0
(HERE / "COHORT_RECONCILIATION.json").write_text(json.dumps(recon, indent=1))

print("STOP CRITERIA:", stop)
print("reconciliation:", {k: recon[k] for k in ("patients", "timepoints_with_label", "total_analysed", "total_labelled_not_analysed")},
      "| reserved analysed", recon["reserved"]["analysed"], "patients with regions", res_pat_with_regions)
fmt = lambda x: "[" + ", ".join(f"{v:+.4f}" for v in x) + "]" if isinstance(x, list) else (f"{x:+.4f}" if isinstance(x, float) else str(x))
want = ["patients defined (P2)", "cases", "P2 T_mean_util_ci", "P2 M_mean_util_ci", "P2 paired_diff_T_minus_M [", "P2 paired_diff_T_minus_M_at", "P2 monolithic utility at",
        "P1 T_mean_util_ci", "P1 M_mean_util_ci", "P1 paired_diff_T_minus_M [", "P0 T_mean_util_ci", "P0 M_mean_util_ci", "P0 paired_diff_T_minus_M [",
        "P2 T authorization", "P2 M authorization", "dice baseline mean_foreground mean", "dice P2_typed mean_foreground mean", "dice P2_mono mean_foreground mean",
        "dice P2_typed mean_foreground paired", "dice P2_mono mean_foreground paired", "dice P2_typed rc paired", "dice P2_mono rc paired", "dice oracle_relabel mean_foreground mean",
        "hd95 baseline mean_foreground mean", "hd95 P2_typed mean_foreground mean", "hd95 P2_mono mean_foreground mean", "P2_typed_minus_P2_mono__dice mean_foreground", "P2_typed_minus_P2_mono__dice rc"]
for v in ("slide", "tiled"):
    print(f"\n=== {v}")
    for r in rows:
        if r["variant"] == v and any(r["item"].startswith(w) for w in (want if v == "slide" else want[:7])):
            print(f"{r['item']:70s} {fmt(r['cases140']):34s} -> {fmt(r['cases155'])}")
