import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
print(f'xet: {os.environ.get("HF_HUB_DISABLE_XET")}')

import numpy as np
import SimpleITK as sitk
from pathlib import Path
from ctrate_downloader import run_download
import pandas as pd

OUT_DIR = Path('/DATA512/ct-rate/lung-volumes')
OUT_DIR.mkdir(parents=True, exist_ok=True)

def resample_volume(
    img: sitk.Image,
    target_spacing_xyz: tuple[float, float, float] = (1.5, 1.5, 1.5),
    default_value: float = -1024.0,
) -> sitk.Image:
    old_spacing = img.GetSpacing()
    old_size = img.GetSize()
    new_size = [
        max(1, int(round(sz * old_sp / new_sp)))
        for sz, old_sp, new_sp in zip(old_size, old_spacing, target_spacing_xyz)
    ]
    return sitk.Resample(
        img,
        new_size,
        sitk.Transform(),
        sitk.sitkLinear,
        img.GetOrigin(),
        target_spacing_xyz,
        img.GetDirection(),
        float(default_value),
        sitk.sitkFloat32,
    )

def pad_or_crop_3d(
    vol,
    target_shape_zyx = (192, 192, 224),
    pad_value = -1024,
):
    out = vol
    pad_width = []

    for axis, tgt in enumerate(target_shape_zyx):
        cur = out.shape[axis]
        if cur > tgt:
            start = (cur - tgt) // 2
            slc = [slice(None)] * 3
            slc[axis] = slice(start, start + tgt)
            out = out[tuple(slc)]
            pad_width.append((0, 0))
        else:
            pad_total = tgt - cur
            pad_before = pad_total // 2
            pad_after = pad_total - pad_before
            pad_width.append((pad_before, pad_after))

    if any(p > 0 for pair in pad_width for p in pair):
        out = np.pad(out, pad_width, mode="constant", constant_values=pad_value)

    return np.ascontiguousarray(out)

def prepare_volumes(
    seg_path,
    volume_path,
    filename,
    meta_idx,
    target_spacing_xyz=(1.5, 1.5, 1.5),
    target_shape_zyx=(224, 192, 224),
):
    out_file = OUT_DIR / f"{filename.removesuffix('.nii.gz')}.npy"
    if out_file.exists():
        return 1

    seg = sitk.ReadImage(str(seg_path))
    seg = sitk.DICOMOrient(seg, "LPS")
    seg_size_xyz = seg.GetSize()
    sx, sy, sz = seg.GetSpacing()

    seg_arr = sitk.GetArrayFromImage(seg)
    lung_mask = (seg_arr >= 10) & (seg_arr <= 14)
    coords = np.argwhere(lung_mask)
    del seg, seg_arr, lung_mask

    D, H, W = seg_size_xyz[2], seg_size_xyz[1], seg_size_xyz[0]
    if coords.size == 0:
        z0, z1, y0, y1, x0, x1 = 0, D, 0, H, 0, W
    else:
        z_min, y_min, x_min = coords.min(axis=0)
        z_max, y_max, x_max = coords.max(axis=0)

        m_bot = int(round(35.0 / sz))
        m_top = int(round(15.0 / sz))
        m_y   = int(round(15.0 / sy))
        m_x   = int(round(10.0 / sx))

        z0, z1 = max(0, int(z_min) - m_bot), min(D, int(z_max) + m_top)
        y0, y1 = max(0, int(y_min) - m_y),   min(H, int(y_max) + m_y)
        x0, x1 = max(0, int(x_min) - m_x),   min(W, int(x_max) + m_x)

    vol = sitk.ReadImage(str(volume_path))
    vol = sitk.DICOMOrient(vol, "LPS")

    vol_crop = sitk.RegionOfInterest(
        vol,
        size=[x1 - x0, y1 - y0, z1 - z0],   # (X, Y, Z)
        index=[x0, y0, z0],                 # (X, Y, Z)
    )
    del vol

    row = meta_idx.loc[filename]
    slope, intercept = float(row.RescaleSlope), float(row.RescaleIntercept)
    cval_raw = (-1024.0 - intercept) / slope

    vol_res = resample_volume(
        vol_crop,
        target_spacing_xyz=target_spacing_xyz,
        default_value=cval_raw,
    )
    del vol_crop

    vol_hu = sitk.GetArrayFromImage(vol_res) * slope + intercept
    vol_int16 = np.rint(vol_hu).clip(-1024, 3071).astype(np.int16)
    vol_int16 = pad_or_crop_3d(
        vol_int16,
        target_shape_zyx=target_shape_zyx,
        pad_value=-1024
    )

    tmp_file = out_file.with_suffix(".tmp.npy")
    np.save(tmp_file, vol_int16)
    tmp_file.rename(out_file)
    return 0

if __name__ == '__main__':
    already_downloaded = np.array([
        el.name.replace(".npy", ".nii.gz") for el in OUT_DIR.rglob("*.npy")
    ])

    data = pd.read_csv('/DATA512/ct-rate/train_predicted_labels.csv')
    data = data[~data['VolumeName'].isin(already_downloaded)]
    
    scans = data.sample(n=5000, random_state=42)
    
    run_download(prepare_volumes, scans['VolumeName'].tolist(), True)