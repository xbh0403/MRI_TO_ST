"""Register DevCCF P56 space to native Allen CCFv3 and resample the six MRI channels into CCFv3.

Why: the P56 DevCCF MRI volumes (256x182x360 @ 50 um) are NOT on the CCFv3 grid (228x160x264 @
50 um). MERFISH cells carry native CCFv3 coordinates, so the MRI must be brought into CCFv3.

How: P56.zip ships P56_CCFv3_20um.nii.gz = the CCFv3 average template already warped into DevCCF
P56 space. Registering native CCFv3 (fixed) to that volume (moving) is a same-image registration
that recovers the DevCCF->CCFv3 mapping. The resulting transform is applied to every MRI channel.

Array convention (matches the pipeline): every volume is handled as a raw array in
(i=LR, j=DV, k=AP) order with spacing = voxel size and identity direction, in the corner
convention: voxel i spans [i*vox, (i+1)*vox) mm, so the ANTs origin (centre of voxel 0) is vox/2. P56 arrays are read verbatim from the NIfTI (no reorientation,
exactly as the pipeline reads them); CCFv3 nrrd is read with index_order='C', giving (LR,DV,AP).

Inputs:  data/external/mri/P56.zip, data/external/ccfv3_native/{average_template,annotation}_{25,50}.nrrd
Run:     make fetch-ccfv3 register      (env: antspyx + pynrrd; paths follow DATA_ROOT/DERIVED_ROOT)
Outputs: data/derived/registration/ (transforms, P56_MRI-<C>_in_CCFv3_50um.nii.gz, qc_registration.json).
         Non-default FLIP_AP / FIXED_RES_UM runs are diagnostics and go to a subdirectory.
"""
import argparse, gzip, io, json, os, sys, time, zipfile
from pathlib import Path

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "64")
import numpy as np
import nibabel as nib
import nrrd
import ants

REPO = Path(os.environ.get("REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO / "shared"))
from modeling.shared.config import (  # noqa: E402
    CCFV3_NATIVE_DIR as CCF, EXTERNAL_DIR, GRID_TAG, REGISTRATION_DIR,
)
FLIP_AP = os.environ.get("FLIP_AP", "1") == "1"          # flip P56 arrays along AP before registering
RES = int(os.environ.get("FIXED_RES_UM", "25"))           # fixed (CCFv3) resolution for registration
OUT = REGISTRATION_DIR
if RES != 25 or not FLIP_AP:                              # diagnostic run: never overwrite the real output
    OUT = OUT / ((f"fixed{RES}um") + ("" if FLIP_AP else "_noflip"))
P56_ZIP = EXTERNAL_DIR / "mri" / "P56.zip"
CONTRASTS = {"T2": "P56/P56_MRI-T2_50um.nii.gz", "ADC": "P56/P56_MRI-adc_50um.nii.gz",
             "DWI": "P56/P56_MRI-dwi_50um.nii.gz", "FA": "P56/P56_MRI-fa_50um.nii.gz",
             "A0": "P56/Extras/P56_MRI-a0_50um.nii.gz", "MTR": "P56/Extras/P56_MRI-MTR_50um.nii.gz"}


# Array (i=LR left->right, j=DV dorsal->ventral, k=AP anterior->posterior) at 50 um -> RAS mm,
# voxel centres at (idx+0.5)*0.05. Only for viewers; the pipeline reads arrays verbatim.
CCF50_AFFINE = np.array([[0.05, 0, 0, 0.025], [0, 0, -0.05, -0.025], [0, -0.05, 0, -0.025], [0, 0, 0, 1.0]])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_zip_nii(member):
    with zipfile.ZipFile(P56_ZIP) as z:
        raw = gzip.decompress(z.read(member))
    fh = nib.FileHolder(fileobj=io.BytesIO(raw))
    arr = np.asarray(nib.Nifti1Image.from_file_map({"image": fh, "header": fh}).dataobj)
    # P56 arrays run posterior->anterior along axis 2 (AP); CCFv3 runs anterior->posterior.
    # (Evidence: CP centroid at AP 11.1 mm of 18 mm in P56 vs 5.3 mm of 13.2 mm in CCFv3.)
    return arr[:, :, ::-1] if FLIP_AP else arr


def to_ants(arr, vox_mm):
    # Corner convention: voxel i spans [i*vox, (i+1)*vox) mm, so its centre is at (i+0.5)*vox.
    # This makes grids of different resolution over the same field of view coincide physically
    # (P56: 12.8x9.1x18.0 mm at 20 and 50 um; CCFv3: 11.4x8.0x13.2 mm at 25 and 50 um) and matches
    # how MERFISH cells are binned (floor(mm / 0.05)).
    return ants.from_numpy(np.ascontiguousarray(arr, dtype=np.float32),
                           origin=(vox_mm / 2,) * 3, spacing=(vox_mm,) * 3)


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else float("nan")


def main():
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    # ---------------- load
    log("loading volumes")
    ccf_t25, _ = nrrd.read(str(CCF / "average_template_25.nrrd"), index_order="C")   # (LR,DV,AP)
    ccf_a25, _ = nrrd.read(str(CCF / "annotation_25.nrrd"), index_order="C")
    ccf_t50, _ = nrrd.read(str(CCF / "average_template_50.nrrd"), index_order="C")
    ccf_a50, _ = nrrd.read(str(CCF / "annotation_50.nrrd"), index_order="C")
    p56_t20 = read_zip_nii("P56/P56_CCFv3_20um.nii.gz").astype(np.float32)          # (LR,DV,AP)
    p56_a20 = read_zip_nii("P56/P56_CCFv3_Annotation_20um.nii.gz")
    log("shapes ccf_t25", ccf_t25.shape, "p56_t20", p56_t20.shape, "ccf_t50", ccf_t50.shape)

    if RES == 50:                       # coarser, faster run; also an independent cross-check
        ccf_t25, ccf_a25 = ccf_t50, ccf_a50
    fixed = to_ants(ccf_t25, RES / 1000)
    moving = to_ants(p56_t20, 0.020)

    # ---------------- registration (moving = P56 space, fixed = native CCFv3)
    log("registering (antsRegistrationSyN[s]: rigid+affine+SyN, MI/CC)")
    reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="antsRegistrationSyN[s]",
                            outprefix=str(OUT / "p56_to_ccfv3_"), verbose=False)
    fwd, inv = reg["fwdtransforms"], reg["invtransforms"]
    log("fwd", fwd, "inv", inv)

    # ---------------- QC 1: intensity agreement in CCFv3 space
    warped = reg["warpedmovout"].numpy()
    m = (ccf_t25 > 0) | (warped > 0)
    r_after = float(np.corrcoef(ccf_t25[m], warped[m])[0, 1])
    # baseline: identity placement (what the old pipeline implicitly assumed)
    ident = ants.resample_image_to_target(moving, fixed, interp_type="linear").numpy()
    m0 = (ccf_t25 > 0) | (ident > 0)
    r_before = float(np.corrcoef(ccf_t25[m0], ident[m0])[0, 1])
    log(f"template r: identity {r_before:.4f} -> registered {r_after:.4f}")

    # ---------------- QC 2: warp native CCFv3 annotation into P56 space, compare with the
    # release's own P56_CCFv3_Annotation (independent of the intensity used to register)
    ann_in_p56 = ants.apply_transforms(fixed=moving, moving=to_ants(ccf_a25.astype(np.float32), RES / 1000),
                                       transformlist=inv, whichtoinvert=[True, False],
                                       interpolator="nearestNeighbor").numpy().astype(np.int64)
    ref = p56_a20.astype(np.int64)
    brain_d = dice(ann_in_p56 > 0, ref > 0)
    agree = float((ann_in_p56[ref > 0] == ref[ref > 0]).mean())
    labs, cnt = np.unique(ref[ref > 0], return_counts=True)
    big = labs[np.argsort(cnt)[::-1][:40]]
    per = {int(l): dice(ann_in_p56 == l, ref == l) for l in big}
    log(f"annotation in P56: brain Dice {brain_d:.4f}, voxel label agreement {agree:.4f}, "
        f"median Dice (40 largest labels) {np.median(list(per.values())):.4f}")

    # ---------------- resample MRI channels into the native CCFv3 50 um grid
    ref50 = to_ants(ccf_t50.astype(np.float32), 0.050)
    mri_ccf = {}
    for name, member in CONTRASTS.items():
        vol = read_zip_nii(member).astype(np.float32)
        assert vol.shape == (256, 182, 360), (name, vol.shape)
        w = ants.apply_transforms(fixed=ref50, moving=to_ants(vol, 0.050), transformlist=fwd,
                                  interpolator="linear").numpy().astype(np.float32)
        mri_ccf[name] = w
        img = nib.Nifti1Image(w, CCF50_AFFINE)
        img.header["descrip"] = GRID_TAG.encode()
        nib.save(img, str(OUT / f"P56_MRI-{name}_in_CCFv3_50um.nii.gz"))
        log("resampled", name, w.shape)
    mask = read_zip_nii("P56/P56_MRI-MaskBrain_50um.nii.gz").astype(np.float32)
    mask_ccf = ants.apply_transforms(fixed=ref50, moving=to_ants(mask, 0.050), transformlist=fwd,
                                     interpolator="nearestNeighbor").numpy() > 0
    mri_mask_vs_ccf = dice(mask_ccf, ccf_a50 > 0)
    log(f"MRI brain mask (warped) vs CCFv3 annotation>0 Dice {mri_mask_vs_ccf:.4f}")

    # MRI left-right midline in CCFv3 grid: best mirror plane of T2 within the brain
    t2 = mri_ccf["T2"]
    lr_centroid_mri = float((np.arange(t2.shape[0])[:, None, None] * mask_ccf).sum() / mask_ccf.sum())
    lr_centroid_ccf = float((np.arange(ccf_a50.shape[0])[:, None, None] * (ccf_a50 > 0)).sum() / (ccf_a50 > 0).sum())

    qc = dict(grid=GRID_TAG, flip_ap=FLIP_AP, fixed_res_um=RES, template_r_identity=r_before, template_r_registered=r_after,
              annotation_in_p56_brain_dice=brain_d, annotation_in_p56_label_agreement=agree,
              annotation_in_p56_dice_40_largest=per,
              mri_mask_vs_ccf_annotation_dice=mri_mask_vs_ccf,
              lr_centroid_vox_mri_mask=lr_centroid_mri, lr_centroid_vox_ccf_annotation=lr_centroid_ccf,
              fwdtransforms=fwd, invtransforms=inv)
    json.dump(qc, open(OUT / "qc_registration.json", "w"), indent=1)
    log("QC written", OUT / "qc_registration.json")


if __name__ == "__main__":
    main()
