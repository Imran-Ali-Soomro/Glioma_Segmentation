"""Round 2, amendment A4: reserved-cohort evaluation on a given region-table folder.  Same computation as
h3_heldout_eval.py of round 1 (correctors regenerated from development data with the same code and seeds), extended
only by (i) authorization AUROC and Brier score on reserved regions and (ii) saving the seed-pooled probabilities.

    python stage1_evaluate.py check6     # 140 cases; must reproduce the saved round-1 utilities
    python stage1_evaluate.py full155    # primary round-2 reserved result
Set REV_VARIANT=slide (primary) or tiled.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rev_common import *  # noqa
import a6_dice_hd95 as A6  # noqa
from dice_summary import summarize  # noqa
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa


def region_arrays(rs):
    S0 = np.array([r["mean_probs"] for r in rs]); pc = np.array([r["pred_class"] for r in rs])
    oh = np.zeros((len(rs), 5)); oh[np.arange(len(rs)), pc] = 1
    size = np.array([r["size_voxels_mm3"] for r in rs], float)
    S1 = np.concatenate([S0, oh, np.log1p(size)[:, None]], 1)
    S2 = np.concatenate([S1, np.array([r["decoder_feat_mean"] for r in rs]), np.array([r["decoder_feat_std"] for r in rs])], 1)
    cvc = np.array([r["class_voxel_counts"] for r in rs], float)
    tied = cvc == cvc.max(1, keepdims=True)
    a_star = np.where(tied[np.arange(len(rs)), pc], pc, tied.argmax(1))
    return {"n": len(rs), "patients": np.array([r["patient"] for r in rs]), "cases": np.array([r["case"] for r in rs]),
            "pred_class": pc, "size_voxels": size, "class_voxel_counts": cvc, "S0": S0, "S1": S1, "S2": S2,
            "label_act": (a_star != pc).astype(int)}


def main(mode):
    held_name, tag = {"check6": ("heldout", "_check6"), "full155": ("heldout155", "155")}[mode]
    HELD = OUT / held_name
    d = load_dev()
    recs = {f: json.loads((HELD / f"fold{f}" / "regions.json").read_text()) for f in range(5)}
    H = {f: region_arrays(recs[f]) for f in range(5)}
    all_cases = sorted({p.stem for p in (HELD / "fold0" / "masks").glob("*.npz")})
    print(f"[{VARIANT} {mode}] cases {len(all_cases)}; regions per network:", {f: H[f]["n"] for f in H}, flush=True)

    X_dev = {"S1": features(d, "S1"), "S2": features(d, "S2")}
    allm = np.ones(d["n"], bool)
    pooled = {}
    for protocol in ("P2", "P1", "P0"):
        fs = "S1" if protocol == "P1" else "S2"
        for arch in ("T", "M"):
            acc = {f: [] for f in range(5)}
            for seed in SEEDS:
                for f in range(5):
                    train = (d["fold"] == f) if protocol == "P2" else allm
                    tagn = 100 + f if protocol == "P2" else 200
                    r = fit_predict(arch, X_dev[fs], d["y_final"], d["pred_class"], d["patients"], train, None, seed, tagn,
                                    X_extra=(H[f][fs], H[f]["pred_class"]))
                    acc[f].append(r["extra_p_final"])
            pooled[(protocol, arch)] = {f: np.mean(acc[f], 0) for f in range(5)}
            print("trained", protocol, arch, flush=True)
    np.savez_compressed(OUT / f"H{tag}_POOLED_PROBS.npz",
                        **{f"{p}_{a}_fold{f}": v[f] for (p, a), v in pooled.items() for f in range(5)})

    pats = sorted(set(H[0]["patients"]))
    results = {"n_patients": len(pats), "n_patients_with_cases": len({c.split("_Timepoint_")[0] for c in all_cases}),
               "n_cases": len(all_cases), "n_cases_with_regions_net0": int(len(set(H[0]["cases"]))),
               "n_regions_per_network": {f: H[f]["n"] for f in H}}
    decisions = {f: {"src": H[f]["pred_class"].copy()} for f in range(5)}
    for f in range(5):
        cvc = H[f]["class_voxel_counts"]; pc = H[f]["pred_class"]
        gain = cvc - cvc[np.arange(H[f]["n"]), pc][:, None]
        decisions[f]["oracle_target"] = np.where(gain.max(1) > 0, gain.argmax(1), pc)

    for protocol in ("P2", "P1", "P0"):
        pu = {"T": [], "M": [], "M_matchedK": []}; net_res = {}; cnt = {"T": [], "M": []}
        auth = {"T": {"auroc": [], "brier": []}, "M": {"auroc": [], "brier": []}}
        for f in range(5):
            dd = H[f]
            pT, pM = pooled[(protocol, "T")][f], pooled[(protocol, "M")][f]
            predT, predM = pT.argmax(1), pM.argmax(1)
            N_T = int((predT != dd["pred_class"]).sum())
            scM, tgM = action_score_and_target(pM, dd["pred_class"])
            sel = np.zeros(dd["n"], bool); sel[np.argsort(-scM, kind="stable")[:N_T]] = True
            predMK = np.where(sel, tgM, dd["pred_class"])
            uT, uM, uMK = (patient_utility(delta_u(p, dd), dd).reindex(pats) for p in (predT, predM, predMK))
            pu["T"].append(uT); pu["M"].append(uM); pu["M_matchedK"].append(uMK)
            for a, pr, p in (("T", predT, pT), ("M", predM, pM)):
                cnt[a].append(edit_counts(pr, dd) | {"rc": class_edit_counts(pr, dd, 4), "netc": class_edit_counts(pr, dd, 1)})
                score = np.clip(1 - p[np.arange(dd["n"]), dd["pred_class"]], 0, 1)
                auth[a]["auroc"].append(float(roc_auc_score(dd["label_act"], score)))
                auth[a]["brier"].append(float(brier_score_loss(dd["label_act"], score)))
            net_res[str(f)] = {"T_mean": float(uT.mean()), "M_mean": float(uM.mean()), "diff": list(boot_ci((uT - uM).dropna().values))}
            decisions[f][f"{protocol}_unw__T"] = predT; decisions[f][f"{protocol}_unw__M"] = predM
            decisions[f][f"{protocol}_unw__M_matchedK"] = predMK
        mT = pd.concat(pu["T"], axis=1).mean(axis=1); mM = pd.concat(pu["M"], axis=1).mean(axis=1)
        mMK = pd.concat(pu["M_matchedK"], axis=1).mean(axis=1)
        ok = mT.notna() & mM.notna() & mMK.notna()
        results.setdefault("n_patients_defined", {})[protocol] = int(ok.sum())
        mT, mM, mMK = mT[ok], mM[ok], mMK[ok]
        results[protocol] = {
            "T_mean_util": float(mT.mean()), "M_mean_util": float(mM.mean()),
            "T_mean_util_ci": list(boot_ci(mT.values)), "M_mean_util_ci": list(boot_ci(mM.values)),
            "T_vs_keep_patients_positive": int((mT > 0).sum()),
            "paired_diff_T_minus_M": list(boot_ci((mT - mM).values)), "T_higher_patients": int((mT > mM).sum()),
            "paired_diff_T_minus_M_at_typed_coverage": list(boot_ci((mT - mMK).values)),
            "mean_util_M_at_typed_coverage": float(mMK.mean()),
            "per_network": net_res,
            "authorization": {a: {k: {"per_network": v[k], "mean": float(np.mean(v[k]))} for k in v} for a, v in auth.items()},
            "patient_values": {"patients": [str(p) for p in mT.index], "T": [float(x) for x in mT.values],
                               "M": [float(x) for x in mM.values], "M_matched": [float(x) for x in mMK.values]},
            "counts_mean_over_networks": {a: {k: (float(np.mean([c[k] for c in cnt[a]])) if not isinstance(cnt[a][0][k], dict) else
                                                  {kk: float(np.mean([c[k][kk] for c in cnt[a]])) for kk in cnt[a][0][k]})
                                              for k in cnt[a][0]} for a in cnt},
        }
        r = results[protocol]
        print(f"{protocol}: n={int(ok.sum())} T {r['T_mean_util']:+.6f} {[round(v, 5) for v in r['T_mean_util_ci'][1:]]} "
              f"M {r['M_mean_util']:+.6f} {[round(v, 5) for v in r['M_mean_util_ci'][1:]]} diff {r['paired_diff_T_minus_M'][0]:+.6f} "
              f"[{r['paired_diff_T_minus_M'][1]:+.5f},{r['paired_diff_T_minus_M'][2]:+.5f}]", flush=True)

    if mode == "check6":
        saved = json.loads((OUT / "H_RESULTS_UTILITY.json").read_text())
        worst = 0.0
        for protocol in ("P2", "P1", "P0"):
            a, b = results[protocol]["patient_values"], saved[protocol]["patient_values"]
            assert a["patients"] == b["patients"], "patient sets differ"
            for k in ("T", "M", "M_matched"):
                worst = max(worst, float(np.max(np.abs(np.array(a[k]) - np.array(b[k])))))
        results["check6_max_abs_difference_to_round1"] = worst
        (OUT / f"H{tag}_RESULTS_UTILITY.json").write_text(json.dumps(results, indent=1, default=float))
        print(f"CHECK 6: maximum absolute difference to the saved round-1 patient utilities = {worst:.3e}")
        assert worst <= 1e-6, "corrector equivalence failed"
        print("CHECK 6 PASSED")
        return
    (OUT / f"H{tag}_RESULTS_UTILITY.json").write_text(json.dumps(results, indent=1, default=float))

    names = {"baseline": "src", "P0_typed": "P0_unw__T", "P0_mono": "P0_unw__M", "P2_typed": "P2_unw__T",
             "P2_mono": "P2_unw__M", "P2_mono_matchedK": "P2_unw__M_matchedK", "oracle_relabel": "oracle_target"}
    np.savez_compressed(OUT / f"H{tag}_DECISIONS.npz", **{f"{k}_fold{f}": decisions[f][k] for f in range(5) for k in decisions[f]})
    jobs = []
    for f in range(5):
        by_case = {}
        for i, r in enumerate(recs[f]):
            by_case.setdefault(r["case"], []).append((i, r))
        for case, items in by_case.items():
            idx = [i for i, _ in items]
            jobs.append((case, HELD / f"fold{f}" / "masks" / f"{case}.npz", [r for _, r in items],
                         {v: [int(decisions[f][k][i]) for i in idx] for v, k in names.items()}, f))
    for f in range(5):
        have = {j[0] for j in jobs if j[4] == f}
        for p_ in sorted((HELD / f"fold{f}" / "masks").glob("*.npz")):
            if p_.stem not in have:
                jobs.append((p_.stem, p_, [], {v: [] for v in names}, f))
    with Pool(10) as p:
        res = p.map(A6.work, [j[:4] for j in jobs], chunksize=4)
    rows = []
    for j, rr in zip(jobs, res):
        for r in rr:
            r["network"] = j[4]; rows.append(r)
    df = pd.DataFrame(rows); df["patient"] = df["case"].str.extract(r"(PatientID_\d+)")[0]
    assert df["case"].nunique() == len(all_cases)
    df.to_csv(OUT / f"H{tag}_DICE_HD95.csv", index=False)
    summ = summarize(df, list(names))
    (OUT / f"H{tag}_RESULTS_DICE_HD95.json").write_text(json.dumps(summ, indent=1, default=float))
    print("DONE", VARIANT, mode, "Dice rows", len(df), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
