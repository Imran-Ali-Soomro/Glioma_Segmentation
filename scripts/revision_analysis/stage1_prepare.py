"""Round 2, amendment A4: sanity checks, conversion and preprocessing of the 15 reserved time points that were never
converted to network input. Writes only below Paper1_Revision2/stage1_data; existing nnU-Net folders are read only.

    python stage1_prepare.py
"""
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); from mriseg_paths import P as _P, CODE as _CODE  # noqa: E402
REPO = _P(r"")
R2 = REPO / "Paper1_Revision2"
DATA = R2 / "stage1_data"
RAW_ALL = REPO / "data" / "raw"
NN_RAW = REPO / "nnUNet_data" / "nnUNet_raw" / "Dataset001_MUGliomaPost"
NN_PRE = REPO / "nnUNet_data" / "nnUNet_preprocessed" / "Dataset001_MUGliomaPost"
CHANNELS = ["t1n", "t1c", "t2w", "t2f"]          # channel order used by the original conversion
RECON = REPO / "Paper1_Revision1" / "code_release" / "COHORT_RECONCILIATION.json"


def pid(case):
    return case.split("_Timepoint_")[0]


def source_files(case):
    p, t = case.split("_Timepoint_")
    d = RAW_ALL / p / f"Timepoint_{t}"
    mods = []
    for m in CHANNELS:
        hit = list(d.glob(f"*brain_{m}.nii*"))
        assert len(hit) == 1, f"{case}: expected exactly one {m} file, found {len(hit)}"
        mods.append(hit[0])
    lab = list(d.glob("*tumorMask.nii*"))
    assert len(lab) == 1, f"{case}: expected exactly one label file, found {len(lab)}"
    return mods, lab[0]


def geometry(path):
    img = nib.load(str(path))
    return (tuple(int(s) for s in img.shape), tuple(round(float(z), 5) for z in img.header.get_zooms()[:3]),
            tuple(np.round(img.affine, 4).ravel().tolist()))


def main():
    cases = json.loads(RECON.read_text())["reserved"]["labelled_but_not_analysed"]
    assert len(cases) == 15
    assign = json.loads((REPO / "split_v2" / "PATIENT_ASSIGNMENT.json").read_text())
    held = set(assign["held_out_patients"])
    assert all(pid(c) in held for c in cases), "a listed case does not belong to a reserved patient"
    assert not any((NN_PRE / "nnUNetPlans_3d_fullres" / f"{c}.pkl").exists() for c in cases), "a listed case is already converted"
    report = {"cases": {}, "checks": {}}

    # ---------------- checks 1 to 3
    converted = sorted(p.name[:-4] for p in (NN_PRE / "nnUNetPlans_3d_fullres").glob("*.pkl"))
    ref = {"shape": set(), "spacing": set(), "affine": set(), "labels": set()}
    for c in converted:
        s, z, a = geometry(NN_RAW / "labelsTr" / f"{c}.nii.gz")
        ref["shape"].add(s); ref["spacing"].add(z); ref["affine"].add(a)
    print(f"converted cases: {len(converted)}; shapes {sorted(ref['shape'])}; spacings {sorted(ref['spacing'])}; "
          f"distinct affines {len(ref['affine'])}", flush=True)
    problems = []
    for c in cases:
        mods, lab = source_files(c)
        geo = [geometry(f) for f in mods + [lab]]
        consistent = all(g == geo[0] for g in geo)
        s, z, a = geo[0]
        values = sorted(int(v) for v in np.unique(np.asanyarray(nib.load(str(lab)).dataobj)))
        in_ref = s in ref["shape"] and z in ref["spacing"] and a in ref["affine"]
        ok = consistent and in_ref and set(values) <= {0, 1, 2, 3, 4}
        report["cases"][c] = {"shape": s, "spacing": z, "five_files_consistent": consistent,
                              "geometry_found_in_converted_cases": in_ref, "label_values": values, "pass": ok}
        if not ok:
            problems.append(c)
        print(f"  {c}: shape {s} spacing {z} consistent={consistent} in_reference={in_ref} labels={values}", flush=True)
    report["checks"]["1_to_3"] = {"failed_cases": problems}
    assert not problems, f"sanity checks 1-3 failed: {problems}"

    # ---------------- check 4: preprocessing equivalence on already converted cases
    plans = PlansManager(str(NN_PRE / "nnUNetResEncUNetMPlans.json"))
    config = plans.get_configuration("3d_fullres")
    dataset_json = json.loads((NN_PRE / "dataset.json").read_text())
    pp = DefaultPreprocessor(verbose=False)
    rng = np.random.default_rng(20261201)
    conv_res = [c for c in converted if pid(c) in held]
    conv_dev = [c for c in converted if pid(c) not in held]
    control = sorted(rng.choice(conv_res, 3, replace=False).tolist()) + sorted(rng.choice(conv_dev, 2, replace=False).tolist())
    eq_dir = DATA / "equivalence"
    eq_dir.mkdir(parents=True, exist_ok=True)
    eq = {}
    for c in control:
        files = [str(NN_RAW / "imagesTr" / f"{c}_{i:04d}.nii.gz") for i in range(4)]
        pp.run_case_save(str(eq_dir / c), files, str(NN_RAW / "labelsTr" / f"{c}.nii.gz"), plans, config, dataset_json)
        new = nnUNetDatasetBlosc2(str(eq_dir), identifiers=[c]).load_case(c)
        old = nnUNetDatasetBlosc2(str(NN_PRE / "nnUNetPlans_3d_fullres"), identifiers=[c]).load_case(c)
        dn, do = np.asarray(new[0]), np.asarray(old[0])
        sn, so = np.asarray(new[1]), np.asarray(old[1])
        same = dn.shape == do.shape and sn.shape == so.shape
        mx = float(np.abs(dn - do).max()) if same else float("inf")
        seg_diff = int((sn != so).sum()) if same else -1
        eq[c] = {"shape_equal": same, "max_abs_image_difference": mx, "differing_label_voxels": seg_diff}
        print(f"  equivalence {c}: image max diff {mx:.2e}, differing label voxels {seg_diff}", flush=True)
    report["checks"]["4_preprocessing_equivalence"] = eq
    bad = [c for c, v in eq.items() if not (v["shape_equal"] and v["max_abs_image_difference"] <= 1e-6 and v["differing_label_voxels"] == 0)]
    assert not bad, f"preprocessing equivalence failed: {bad}"

    # ---------------- conversion and preprocessing of the 15 cases
    raw_i, raw_l, out = DATA / "raw" / "imagesTr", DATA / "raw" / "labelsTr", DATA / "preprocessed"
    for d in (raw_i, raw_l, out):
        d.mkdir(parents=True, exist_ok=True)
    for c in cases:
        mods, lab = source_files(c)
        files = []
        for i, f in enumerate(mods):
            dst = raw_i / f"{c}_{i:04d}.nii.gz"
            shutil.copy(f, dst); files.append(str(dst))
        shutil.copy(lab, raw_l / f"{c}.nii.gz")
        pp.run_case_save(str(out / c), files, str(raw_l / f"{c}.nii.gz"), plans, config, dataset_json)
        data, seg = nnUNetDatasetBlosc2(str(out), identifiers=[c]).load_case(c)[:2]
        vals = sorted(int(v) for v in np.unique(np.asarray(seg)))
        report["cases"][c]["preprocessed_shape"] = list(np.asarray(data).shape)
        report["cases"][c]["preprocessed_label_values"] = vals
        assert set(vals) <= {-1, 0, 1, 2, 3, 4}, (c, vals)
        print(f"  preprocessed {c}: {np.asarray(data).shape} labels {vals}", flush=True)
    (DATA / "STAGE1_SANITY_REPORT.json").write_text(json.dumps(report, indent=1))
    print("ALL CHECKS 1-4 PASSED; 15 cases preprocessed")


if __name__ == "__main__":
    main()
