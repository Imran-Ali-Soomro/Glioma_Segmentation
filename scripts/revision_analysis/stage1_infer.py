"""Round 2, amendment A4: (check 5) re-infer already evaluated reserved cases and compare with the saved region
tables, then run the frozen base networks on the 15 newly preprocessed cases and build the 155-case region tables
(saved 140-case tables reused unchanged, 15 cases added, ordered by case identifier as in round 1).

    python stage1_infer.py
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract_regions_and_masks as X  # noqa: E402  (frozen round-1 extraction code)

REPO = X.REPO
R2 = REPO / "Paper1_Revision2"
NEW_PRE = R2 / "stage1_data" / "preprocessed"
OUT = {"sliding": HERE / "outputs_slide", "tiled": HERE / "outputs"}
INFER = {"sliding": X.infer_volume_sliding, "tiled": X.infer_volume_softmax}


def records_for(cid, fold, net, patch, cap, ds, mode):
    """Same region definition and record fields as the round-1 extraction loop."""
    data, seg, _, _ = ds.load_case(cid)
    data = np.asarray(data)
    seg = np.asarray(seg)[0].astype(np.int64)
    probs, feat = INFER[mode](net, data, patch, X.DEVICE, cap)
    pred = probs.argmax(axis=0)
    struct3d = ndimage.generate_binary_structure(3, 1)
    recs = []
    for c in range(1, X.NUM_CLASSES):
        mask = pred == c
        if not mask.any():
            continue
        labeled, n_comp = ndimage.label(mask, structure=struct3d)
        sizes = np.bincount(labeled.ravel(), minlength=n_comp + 1)
        objects = ndimage.find_objects(labeled)
        for comp_id in range(1, n_comp + 1):
            size = int(sizes[comp_id])
            if size < X.MIN_COMPONENT_SIZE_VOXELS:
                continue
            slc = objects[comp_id - 1]
            m = labeled[slc] == comp_id
            seg_l, probs_l, feat_l = seg[slc], probs[(slice(None),) + slc], feat[(slice(None),) + slc]
            recs.append({
                "patient": X.patient_of(cid), "case": cid, "base_network": fold, "pred_class": c,
                "cc_class": c, "cc_label": int(comp_id), "size_voxels_mm3": size,
                "class_voxel_counts": [int(np.sum(seg_l[m] == k)) for k in range(X.NUM_CLASSES)],
                "mean_probs": [float(probs_l[k][m].mean()) for k in range(X.NUM_CLASSES)],
                "decoder_feat_mean": [float(feat_l[k][m].mean()) for k in range(feat.shape[0])],
                "decoder_feat_std": [float(feat_l[k][m].std()) for k in range(feat.shape[0])],
            })
    return recs, pred, seg


def main():
    new_cases = sorted(p.name[:-4] for p in NEW_PRE.glob("*.pkl"))
    assert len(new_cases) == 15
    pre = X.NNUNET_DATA / "nnUNet_preprocessed" / X.DATASET
    plans = json.loads((pre / f"{X.PLANS_NAME}.json").read_text())
    dataset_json = json.loads((pre / "dataset.json").read_text())
    old = {m: {f: json.loads((OUT[m] / "heldout" / f"fold{f}" / "regions.json").read_text()) for f in range(5)} for m in OUT}
    old_cases = sorted({p.stem for p in (OUT["sliding"] / "heldout" / "fold0" / "masks").glob("*.npz")})
    assert len(old_cases) == 140 and not set(old_cases) & set(new_cases)
    rng = np.random.default_rng(20261201)
    control = {f: sorted(rng.choice(old_cases, 3, replace=False).tolist()) for f in range(5)}
    report = {"control_cases": control, "equivalence": {}, "new_regions": {}}

    for fold in range(5):
        t0 = time.time()
        ckpt = (X.NNUNET_DATA / "nnUNet_results" / X.DATASET / f"{X.TRAINER_NAME}__{X.PLANS_NAME}__3d_fullres"
                / f"fold_{fold}" / "checkpoint_final.pth")
        net, patch = X.build_network(plans, dataset_json, X.DEVICE)
        net.load_state_dict(torch.load(str(ckpt), map_location=X.DEVICE, weights_only=False)["network_weights"])
        net.eval()
        cap = X.DecoderFeatureCapture(net)
        ds_old = X.nnUNetDatasetBlosc2(str(pre / "nnUNetPlans_3d_fullres"), identifiers=control[fold])
        ds_new = X.nnUNetDatasetBlosc2(str(NEW_PRE), identifiers=new_cases)
        with torch.no_grad():
            for mode in OUT:
                # check 5
                for cid in control[fold]:
                    recs, pred, _ = records_for(cid, fold, net, patch, cap, ds_old, mode)
                    ref = [r for r in old[mode][fold] if r["case"] == cid]
                    key = lambda r: (r["pred_class"], r["cc_label"], r["size_voxels_mm3"])
                    same = [key(r) for r in recs] == [key(r) for r in ref]
                    dp = max((float(np.max(np.abs(np.array(a["mean_probs"]) - np.array(b["mean_probs"])))) for a, b in zip(recs, ref)), default=0.0)
                    df = max((float(np.max(np.abs(np.array(a["decoder_feat_mean"]) - np.array(b["decoder_feat_mean"])))) for a, b in zip(recs, ref)), default=0.0)
                    saved = np.load(OUT[mode] / "heldout" / f"fold{fold}" / "masks" / f"{cid}.npz")["pred"]
                    vox = int((saved != pred).sum())
                    report["equivalence"][f"{mode}|fold{fold}|{cid}"] = {"same_regions": same, "n_regions": len(recs), "max_abs_mean_prob_diff": dp,
                                                                          "max_abs_decoder_mean_diff": df, "differing_predicted_voxels": vox}
                    print(f"check5 {mode} fold{fold} {cid}: regions same={same} ({len(recs)}), prob diff {dp:.2e}, feat diff {df:.2e}, voxels {vox}", flush=True)
                    assert same and dp <= 1e-3, "inference equivalence failed"
                # the 15 new cases
                out_dir = OUT[mode] / "heldout155" / f"fold{fold}"
                (out_dir / "masks").mkdir(parents=True, exist_ok=True)
                new_recs = []
                for cid in new_cases:
                    recs, pred, seg = records_for(cid, fold, net, patch, cap, ds_new, mode)
                    new_recs += recs
                    np.savez_compressed(out_dir / "masks" / f"{cid}.npz", pred=pred.astype(np.uint8), seg=seg.astype(np.int8))
                for p in (OUT[mode] / "heldout" / f"fold{fold}" / "masks").glob("*.npz"):
                    shutil.copy2(p, out_dir / "masks" / p.name)
                merged = sorted(old[mode][fold] + new_recs, key=lambda r: r["case"])     # stable: order within a case is kept
                (out_dir / "regions.json").write_text(json.dumps(merged))
                report["new_regions"][f"{mode}|fold{fold}"] = {"previous_regions": len(old[mode][fold]), "new_regions": len(new_recs), "total": len(merged),
                                                                "cases_with_masks": len(list((out_dir / "masks").glob("*.npz")))}
                print(f"{mode} fold{fold}: {len(old[mode][fold])} + {len(new_recs)} = {len(merged)} regions; masks {report['new_regions'][f'{mode}|fold{fold}']['cases_with_masks']}", flush=True)
        cap.remove()
        print(f"fold {fold} done in {time.time() - t0:.0f}s", flush=True)
    (R2 / "stage1_data" / "STAGE1_INFERENCE_REPORT.json").write_text(json.dumps(report, indent=1))
    print("CHECK 5 PASSED; 155-case region tables written")


if __name__ == "__main__":
    main()
