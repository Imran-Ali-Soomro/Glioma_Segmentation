"""Round 2, amendment A5: voxel-share head and expected-utility decision rule (definitions fixed in
REVISION2_PROTOCOL.md before this code was run).  Sliding-window inference (primary variant).

    python stage2_voxel_share.py dev        # development cohort, out of fold
    python stage2_voxel_share.py reserved   # reserved cohort, 155 cases, run once
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rev_common import *  # noqa
from rev_common import _split_patients, _train  # noqa
import a6_dice_hd95 as A6  # noqa
from dice_summary import summarize  # noqa
from stage1_evaluate import region_arrays  # noqa

assert VARIANT == "slide"
BINS = 10


def shares(d):
    """Ground-truth voxel shares and the labelled-voxel count of every region."""
    c = d["class_voxel_counts"]; n_lab = c.sum(1)
    s = np.divide(c, n_lab[:, None], out=np.zeros_like(c), where=n_lab[:, None] > 0)
    return s, n_lab


def fit_share(X, s, n_lab, patients, train_mask, targets, seed, tag):
    """Soft-target cross-entropy on labelled training rows; returns predicted shares for each matrix in targets."""
    labelled = train_mask & (n_lab > 0)
    fit_p, val_p = _split_patients(set(patients[train_mask]), seed, tag)
    fit = labelled & np.isin(patients, list(fit_p)); val = labelled & np.isin(patients, list(val_p))
    sc = StandardScaler().fit(X[labelled])
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    torch.manual_seed(seed * 10 + tag)
    model = ModelM(X.shape[1])                                  # the monolithic trunk and five-output head
    loss = lambda x, y: -(y * torch.log_softmax(model(x), dim=1)).sum(1).mean()
    model = _train(model, loss, (t(sc.transform(X[fit])), t(s[fit])), (t(sc.transform(X[val])), t(s[val])), seed)
    with torch.no_grad():
        return [torch.softmax(model(t(sc.transform(Z))), dim=1).numpy() for Z in targets]


def eu_decision(q, src):
    """Relabel to argmax q if its predicted share is strictly greater than that of the current class."""
    n = len(src); best = q.argmax(1)
    return np.where(q[np.arange(n), best] > q[np.arange(n), src], best, src)


def eu_ranking(q, src, size):
    """Best non-source class and expected voxel gain (primary) and per-voxel gain (secondary)."""
    n = len(src); m = q.copy(); m[np.arange(n), src] = -1.0
    target = m.argmax(1)
    per_voxel = q[np.arange(n), target] - q[np.arange(n), src]
    return target, size * per_voxel, per_voxel


def top_k(score, target, src, k):
    sel = np.zeros(len(src), bool); sel[np.argsort(-score, kind="stable")[:k]] = True
    return np.where(sel, target, src)


def share_quality(pred, s, n_lab):
    m = n_lab > 0
    err = np.abs(pred[m] - s[m]); w = n_lab[m]
    out = {"n_regions": int(m.sum()),
           "mae_per_class": {c: float(err[:, i].mean()) for i, c in enumerate(CLASS_NAMES)}, "mae": float(err.mean()),
           "voxel_weighted_mae_per_class": {c: float((err[:, i] * w).sum() / w.sum()) for i, c in enumerate(CLASS_NAMES)},
           "voxel_weighted_mae": float((err.mean(1) * w).sum() / w.sum())}
    p, o = pred[m].ravel(), s[m].ravel()
    idx = np.minimum((p * BINS).astype(int), BINS - 1)
    table = []
    for b in range(BINS):
        k = idx == b
        table.append({"bin": b, "n": int(k.sum()), "mean_predicted": float(p[k].mean()) if k.any() else None,
                      "mean_observed": float(o[k].mean()) if k.any() else None})
    out["calibration_pooled_bins"] = table
    out["calibration_gap"] = float(sum(r["n"] * abs(r["mean_predicted"] - r["mean_observed"]) for r in table if r["n"]) / len(p))
    per_class = {}
    for i, c in enumerate(CLASS_NAMES):
        p, o = pred[m][:, i], s[m][:, i]; idx = np.minimum((p * BINS).astype(int), BINS - 1)
        per_class[c] = float(sum((idx == b).sum() * abs(p[idx == b].mean() - o[idx == b].mean()) for b in range(BINS) if (idx == b).any()) / len(p))
    out["calibration_gap_per_class"] = per_class
    return out


def disagreement(eu, other, dd):
    diff = eu != other
    return {"fraction": float(diff.mean()), "n": int(diff.sum()),
            "net_voxel_utility_voxel_share_rule": float(delta_u(eu, dd)[diff].sum()),
            "net_voxel_utility_other": float(delta_u(other, dd)[diff].sum())}


def stat(u):
    return list(boot_ci(u.values))


def run_dev():
    d = load_dev(); src, size = d["pred_class"], d["size_voxels"]
    s, n_lab = shares(d)
    z = np.load(OUT / "oof_P2_unw.npz")
    ref = {a: np.mean([z[f"{a}_p_final_seed{k}"] for k in SEEDS], 0) for a in ("T", "M")}
    results = {"n_regions": int(d["n"]), "n_regions_without_labelled_voxel": int((n_lab == 0).sum())}
    Q = {}
    for protocol in ("P2", "P1", "P0"):
        X = features(d, PROTOCOL_FEATURES[protocol])
        acc = np.zeros((d["n"], 5))
        for seed in SEEDS:
            for tag, tr, te in iter_splits(d, protocol):
                acc[te] += fit_share(X, s, n_lab, d["patients"], tr, [X[te]], seed, tag)[0]
        Q[protocol] = acc / len(SEEDS)
        print("trained", protocol, flush=True)
    np.savez_compressed(OUT / "S2_VOXSHARE_DEV_Q.npz", **Q)
    zall = {p: np.load(OUT / f"oof_{p}_unw.npz") for p in ("P2", "P1", "P0")}
    decisions = {"baseline": src}
    for protocol, q in Q.items():
        pT = np.mean([zall[protocol][f"T_p_final_seed{k}"] for k in SEEDS], 0)
        pM = np.mean([zall[protocol][f"M_p_final_seed{k}"] for k in SEEDS], 0)
        eu, dT, dM = eu_decision(q, src), pT.argmax(1), pM.argmax(1)
        U = {k: patient_utility(delta_u(v, d), d) for k, v in (("voxel_share", eu), ("typed", dT), ("mono", dM))}
        r = {"mean_utility": {k: stat(u) for k, u in U.items()},
             "paired_voxel_share_minus_typed": stat(U["voxel_share"] - U["typed"]),
             "paired_voxel_share_minus_mono": stat(U["voxel_share"] - U["mono"]),
             "patients": int(len(U["voxel_share"])),
             "counts": {"voxel_share": edit_counts(eu, d) | {"rc": class_edit_counts(eu, d, 4), "netc": class_edit_counts(eu, d, 1)},
                        "typed": edit_counts(dT, d), "mono": edit_counts(dM, d)},
             "total_voxel_utility": {k: float(delta_u(v, d).sum()) for k, v in (("voxel_share", eu), ("typed", dT), ("mono", dM))},
             "disagreement": {"vs_typed": disagreement(eu, dT, d), "vs_mono": disagreement(eu, dM, d)},
             "share_quality": share_quality(q, s, n_lab)}
        target, voxel_gain, per_voxel = eu_ranking(q, src, size)
        scT, tgT = action_score_and_target(pT, src); scM, tgM = action_score_and_target(pM, src)
        matched = {}
        for name, K in (("typed", int((dT != src).sum())), ("mono", int((dM != src).sum())), ("voxel_share", int((eu != src).sum()))):
            u = {"voxel_share": patient_utility(delta_u(top_k(voxel_gain, target, src, K), d), d),
                 "voxel_share_per_voxel_ranking": patient_utility(delta_u(top_k(per_voxel, target, src, K), d), d),
                 "typed": patient_utility(delta_u(top_k(scT, tgT, src, K), d), d),
                 "mono": patient_utility(delta_u(top_k(scM, tgM, src, K), d), d)}
            matched[f"K_of_{name}"] = {"K": K, "mean_utility": {k: stat(v) for k, v in u.items()},
                                       "paired_voxel_share_minus_typed": stat(u["voxel_share"] - u["typed"]),
                                       "paired_voxel_share_minus_mono": stat(u["voxel_share"] - u["mono"]),
                                       "paired_per_voxel_ranking_minus_typed": stat(u["voxel_share_per_voxel_ranking"] - u["typed"]),
                                       "paired_per_voxel_ranking_minus_mono": stat(u["voxel_share_per_voxel_ranking"] - u["mono"])}
        r["matched_coverage"] = matched
        results[protocol] = r
        decisions[f"{protocol}_voxel_share"] = eu
        if protocol == "P2":
            decisions["P2_typed"], decisions["P2_mono"] = dT, dM
        m = r["mean_utility"]
        print(f"{protocol}: voxel-share {m['voxel_share'][0]:+.5f} [{m['voxel_share'][1]:+.5f},{m['voxel_share'][2]:+.5f}] "
              f"typed {m['typed'][0]:+.5f} mono {m['mono'][0]:+.5f} acted {r['counts']['voxel_share']['acted']}", flush=True)
    results["reference_base_probabilities_as_shares"] = share_quality(d["S2"][:, :5], s, n_lab)
    np.savez_compressed(OUT / "S2_VOXSHARE_DEV_DECISIONS.npz", **decisions)
    # Dice / HD95
    jobs = []
    for f in range(5):
        fresh = json.loads((OUT / "dev" / f"fold{f}" / "regions.json").read_text())
        by_case = {}
        for rec in fresh:
            by_case.setdefault(rec["case"], []).append(rec)
        for case, regs in by_case.items():
            idx = np.flatnonzero(d["cases"] == case)
            assert len(idx) == len(regs) and all(d["pred_class"][i] == r_["pred_class"] and int(size[i]) == r_["size_voxels_mm3"] for i, r_ in zip(idx, regs))
            jobs.append((case, OUT / "dev" / f"fold{f}" / "masks" / f"{case}.npz", regs, {v: [int(x[i]) for i in idx] for v, x in decisions.items()}))
        have = {j[0] for j in jobs}
        for p in sorted((OUT / "dev" / f"fold{f}" / "masks").glob("*.npz")):
            if p.stem not in have:
                jobs.append((p.stem, p, [], {v: [] for v in decisions}))
    with Pool(10) as pool:
        res = pool.map(A6.work, jobs, chunksize=4)
    df = pd.DataFrame([r for rr in res for r in rr]); df["patient"] = df["case"].str.extract(r"(PatientID_\d+)")[0]
    df.to_csv(OUT / "S2_VOXSHARE_DEV_DICE.csv", index=False)
    summ = summarize(df, list(decisions))
    for col in ("dice", "hd95"):          # paired contrasts against the correctors
        t = df.groupby(["patient", "variant", "cls"])[col].mean().unstack(["variant", "cls"])
        for other in ("P2_typed", "P2_mono"):
            fa = pd.concat([t[("P2_voxel_share", c)] for c in CLASS_NAMES[1:]], axis=1).mean(axis=1)
            fb = pd.concat([t[(other, c)] for c in CLASS_NAMES[1:]], axis=1).mean(axis=1)
            summ.setdefault("voxel_share_minus", {})[f"{other}__{col}__mean_foreground"] = list(boot_ci((fa - fb).dropna().values))
    results["dice_summary"] = summ
    (OUT / "S2_VOXSHARE_DEV.json").write_text(json.dumps(results, indent=1, default=float))
    print("DONE dev")


def run_reserved():
    assert (OUT / "S2_VOXSHARE_DEV.json").exists(), "run the development analysis first"
    assert not (OUT / "S2_VOXSHARE_RESERVED.json").exists(), "the reserved analysis is run once"
    d = load_dev(); s, n_lab = shares(d)
    HELD = OUT / "heldout155"
    recs = {f: json.loads((HELD / f"fold{f}" / "regions.json").read_text()) for f in range(5)}
    H = {f: region_arrays(recs[f]) for f in range(5)}
    probs = np.load(OUT / "H155_POOLED_PROBS.npz")
    decisions_saved = np.load(OUT / "H155_DECISIONS.npz")
    allm = np.ones(d["n"], bool)
    Q = {}
    for protocol in ("P2", "P1", "P0"):
        fs = PROTOCOL_FEATURES[protocol]; X = features(d, fs)
        acc = {f: 0 for f in range(5)}
        for seed in SEEDS:
            if protocol == "P2":
                for f in range(5):
                    acc[f] = acc[f] + fit_share(X, s, n_lab, d["patients"], d["fold"] == f, [H[f][fs]], seed, 100 + f)[0]
            else:
                out = fit_share(X, s, n_lab, d["patients"], allm, [H[f][fs] for f in range(5)], seed, 200)
                for f in range(5):
                    acc[f] = acc[f] + out[f]
        Q[protocol] = {f: acc[f] / len(SEEDS) for f in range(5)}
        print("trained", protocol, flush=True)
    np.savez_compressed(OUT / "S2_VOXSHARE_RESERVED_Q.npz", **{f"{p}_fold{f}": v for p, x in Q.items() for f, v in x.items()})
    pats = sorted(set(H[0]["patients"]))
    mean_nets = lambda L: pd.concat(L, axis=1).mean(axis=1)
    results = {"n_patients": len(pats), "n_cases": len(list((HELD / "fold0" / "masks").glob("*.npz")))}
    decisions = {f: {"baseline": H[f]["pred_class"]} for f in range(5)}
    for protocol in ("P2", "P1", "P0"):
        U = {k: [] for k in ("voxel_share", "typed", "mono")}; MC = {}; per_net = {}; qual = []; ref_qual = []; dis = {"vs_typed": [], "vs_mono": []}
        counts = []
        for f in range(5):
            dd = H[f]; src, size = dd["pred_class"], dd["size_voxels"]; q = Q[protocol][f]
            pT, pM = probs[f"{protocol}_T_fold{f}"], probs[f"{protocol}_M_fold{f}"]
            eu, dT, dM = eu_decision(q, src), pT.argmax(1), pM.argmax(1)
            assert np.array_equal(dT, decisions_saved[f"{protocol}_unw__T_fold{f}"])
            u = {k: patient_utility(delta_u(v, dd), dd).reindex(pats) for k, v in (("voxel_share", eu), ("typed", dT), ("mono", dM))}
            for k in U:
                U[k].append(u[k])
            per_net[str(f)] = {"voxel_share": float(u["voxel_share"].mean()), "minus_typed": list(boot_ci((u["voxel_share"] - u["typed"]).dropna().values)),
                               "minus_mono": list(boot_ci((u["voxel_share"] - u["mono"]).dropna().values))}
            counts.append(edit_counts(eu, dd))
            sh, nl = shares(dd); qual.append(share_quality(q, sh, nl)); ref_qual.append(share_quality(dd["S0"], sh, nl))
            dis["vs_typed"].append(disagreement(eu, dT, dd)); dis["vs_mono"].append(disagreement(eu, dM, dd))
            target, voxel_gain, per_voxel = eu_ranking(q, src, size)
            scT, tgT = action_score_and_target(pT, src); scM, tgM = action_score_and_target(pM, src)
            for name, K in (("typed", int((dT != src).sum())), ("mono", int((dM != src).sum())), ("voxel_share", int((eu != src).sum()))):
                v = {"voxel_share": top_k(voxel_gain, target, src, K), "voxel_share_per_voxel_ranking": top_k(per_voxel, target, src, K),
                     "typed": top_k(scT, tgT, src, K), "mono": top_k(scM, tgM, src, K)}
                slot = MC.setdefault(f"K_of_{name}", {"K": [], **{k: [] for k in v}})
                slot["K"].append(K)
                for k, x in v.items():
                    slot[k].append(patient_utility(delta_u(x, dd), dd).reindex(pats))
            decisions[f][f"{protocol}_voxel_share"] = eu
            if protocol == "P2":
                decisions[f]["P2_typed"], decisions[f]["P2_mono"] = dT, dM
        mu = {k: mean_nets(v) for k, v in U.items()}
        ok = mu["voxel_share"].notna() & mu["typed"].notna() & mu["mono"].notna()
        mu = {k: v[ok] for k, v in mu.items()}
        avg = lambda L, key: float(np.mean([x[key] for x in L]))
        r = {"patients": int(ok.sum()), "mean_utility": {k: stat(v) for k, v in mu.items()},
             "paired_voxel_share_minus_typed": stat(mu["voxel_share"] - mu["typed"]),
             "paired_voxel_share_minus_mono": stat(mu["voxel_share"] - mu["mono"]), "per_network": per_net,
             "counts_mean_over_networks": {k: avg(counts, k) for k in counts[0]},
             "share_quality_mean_over_networks": {k: avg(qual, k) for k in ("mae", "voxel_weighted_mae", "calibration_gap")}
             | {"mae_per_class": {c: float(np.mean([x["mae_per_class"][c] for x in qual])) for c in CLASS_NAMES},
                "voxel_weighted_mae_per_class": {c: float(np.mean([x["voxel_weighted_mae_per_class"][c] for x in qual])) for c in CLASS_NAMES},
                "calibration_gap_per_class": {c: float(np.mean([x["calibration_gap_per_class"][c] for x in qual])) for c in CLASS_NAMES}},
             "share_quality_per_network": qual,
             "reference_base_probabilities_as_shares": {k: avg(ref_qual, k) for k in ("mae", "voxel_weighted_mae", "calibration_gap")},
             "disagreement_mean_over_networks": {k: {m: avg(v, m) for m in v[0]} for k, v in dis.items()}, "matched_coverage": {}}
        for name, slot in MC.items():
            u = {k: mean_nets(slot[k])[ok] for k in ("voxel_share", "voxel_share_per_voxel_ranking", "typed", "mono")}
            r["matched_coverage"][name] = {"K_mean_over_networks": float(np.mean(slot["K"])), "mean_utility": {k: stat(v) for k, v in u.items()},
                                           "paired_voxel_share_minus_typed": stat(u["voxel_share"] - u["typed"]),
                                           "paired_voxel_share_minus_mono": stat(u["voxel_share"] - u["mono"]),
                                           "paired_per_voxel_ranking_minus_typed": stat(u["voxel_share_per_voxel_ranking"] - u["typed"]),
                                           "paired_per_voxel_ranking_minus_mono": stat(u["voxel_share_per_voxel_ranking"] - u["mono"])}
        results[protocol] = r
        m = r["mean_utility"]
        print(f"{protocol}: voxel-share {m['voxel_share'][0]:+.5f} [{m['voxel_share'][1]:+.5f},{m['voxel_share'][2]:+.5f}] "
              f"typed {m['typed'][0]:+.5f} mono {m['mono'][0]:+.5f}", flush=True)
    names = list(decisions[0])
    jobs = []
    for f in range(5):
        by_case = {}
        for i, rec in enumerate(recs[f]):
            by_case.setdefault(rec["case"], []).append((i, rec))
        for case, items in by_case.items():
            idx = [i for i, _ in items]
            jobs.append((case, HELD / f"fold{f}" / "masks" / f"{case}.npz", [r_ for _, r_ in items], {v: [int(decisions[f][v][i]) for i in idx] for v in names}, f))
        have = {j[0] for j in jobs if j[4] == f}
        for p in sorted((HELD / f"fold{f}" / "masks").glob("*.npz")):
            if p.stem not in have:
                jobs.append((p.stem, p, [], {v: [] for v in names}, f))
    with Pool(10) as pool:
        res = pool.map(A6.work, [j[:4] for j in jobs], chunksize=4)
    rows = []
    for j, rr in zip(jobs, res):
        for row in rr:
            row["network"] = j[4]; rows.append(row)
    df = pd.DataFrame(rows); df["patient"] = df["case"].str.extract(r"(PatientID_\d+)")[0]
    df.to_csv(OUT / "S2_VOXSHARE_RESERVED_DICE.csv", index=False)
    summ = summarize(df, names)
    for col in ("dice", "hd95"):
        t = df.groupby(["patient", "variant", "cls"])[col].mean().unstack(["variant", "cls"])
        for other in ("P2_typed", "P2_mono"):
            fa = pd.concat([t[("P2_voxel_share", c)] for c in CLASS_NAMES[1:]], axis=1).mean(axis=1)
            fb = pd.concat([t[(other, c)] for c in CLASS_NAMES[1:]], axis=1).mean(axis=1)
            summ.setdefault("voxel_share_minus", {})[f"{other}__{col}__mean_foreground"] = list(boot_ci((fa - fb).dropna().values))
    results["dice_summary"] = summ
    (OUT / "S2_VOXSHARE_RESERVED.json").write_text(json.dumps(results, indent=1, default=float))
    print("DONE reserved")


if __name__ == "__main__":
    {"dev": run_dev, "reserved": run_reserved}[sys.argv[1]]()
