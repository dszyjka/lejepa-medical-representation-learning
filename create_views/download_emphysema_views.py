import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
print(f'xet: {os.environ.get("HF_HUB_DISABLE_XET")}')

import gc
import numpy as np
import pandas as pd
import SimpleITK as sitk
from pathlib import Path
from scipy.ndimage import map_coordinates
from ctrate_downloader import run_download
from scipy.spatial.transform import Rotation

OUT_DIR = Path('lejepa-medical-representation-learning/data/ct-rate/emphysema-views')
OUT_DIR.mkdir(parents=True, exist_ok=True)

def extract_oblique_slice(volume,
                          center_vox,
                          u, 
                          v,
                          cval=-1024.0,
                          spacing=(1.0, 1.0, 1.0),
                          out_spacing=1.0,
                          out_shape=(224, 224)
                          ):
    H, W = out_shape
    spacing = np.asarray(spacing, dtype=np.float32)
    center_vox = np.asarray(center_vox, dtype=np.float32)
    
    ys = (np.arange(H, dtype=np.float32) - (H - 1) / 2.0) * out_spacing
    xs = (np.arange(W, dtype=np.float32) - (W - 1) / 2.0) * out_spacing
    grid_y, grid_x = np.meshgrid(ys, xs, indexing='ij')
    
    delta_mm = grid_y[..., None] * u + grid_x[..., None] * v
    coords_voxel = center_vox + delta_mm / spacing
    
    return map_coordinates(
        volume,
        coords_voxel.transpose(2, 0, 1),
        order=1,
        mode="constant",
        cval=cval,
        output=np.float32
    )
    
def sample_oblique_planes(
    n_views=4,
    min_angle_deg=30.0,
    initial_normals=None,
    rng=None,
    max_attempts=500,
):
    rng = rng or np.random.default_rng()
    cos_thresh = np.cos(np.deg2rad(min_angle_deg))
    planes = []
    normals = list(initial_normals) if initial_normals is not None else []
    attempts = 0

    while len(planes) < n_views and attempts < max_attempts:
        attempts += 1
        R = Rotation.random(random_state=rng).as_matrix().astype(np.float32)
        u, v, n = R[0], R[1], R[2]

        if all(abs(np.dot(n, prev_n)) <= cos_thresh for prev_n in normals):
            planes.append((u, v, n))
            normals.append(n)

    while len(planes) < n_views:
        R = Rotation.random(random_state=rng).as_matrix().astype(np.float32)
        planes.append((R[0], R[1], R[2]))

    return planes

def prepare_emphysema_views(seg_path, volume, filename, meta_idx):
    # lung keys in totalsegmentator v2 = [10, 11, 12, 13, 14]
    
    rng = np.random.default_rng()
    
    out_file = OUT_DIR / f"{filename.removesuffix('.nii.gz')}.npy"
    if out_file.exists():
        return 1
    
    seg = sitk.ReadImage(str(seg_path))
    spacing = seg.GetSpacing()[::-1]
    spacing_arr = np.asarray(spacing, dtype=np.float32)
    seg = sitk.GetArrayFromImage(seg)
    
    lung_mask = (seg > 9) & (seg < 15)
    
    del seg
    gc.collect()

    z_indices = np.flatnonzero(lung_mask.any(axis=(1, 2)))
    if len(z_indices) == 0:
        return 2
    
    z_min, z_max = z_indices[0], z_indices[-1]
    height = z_max - z_min
    
    z_low = int(z_min + 0.20 * height)
    z_high = int(z_min + 0.80 * height)
    
    valid_z = z_low + np.flatnonzero(lung_mask[z_low:z_high].any(axis=(1, 2)))
    if len(valid_z) == 0:
        return 2
    
    z = rng.choice(valid_z)
    ys, xs = np.nonzero(lung_mask[z])
    idx = rng.integers(len(ys))
    center_vox = np.array([z, ys[idx], xs[idx]])
    
    del lung_mask
    gc.collect()
    
    row = meta_idx.loc[filename]
    slope, intercept = float(row.RescaleSlope), float(row.RescaleIntercept)
    cval_raw = (-1024.0 - intercept) / slope
    
    jitter_mm = 10.0

    axial_u = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    axial_v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    axial_n = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    oblique_planes = sample_oblique_planes(
        n_views=4,
        min_angle_deg=30.0,
        initial_normals=[axial_n],
        rng=rng,
    )

    planes = [(axial_u, axial_v, axial_n, 0.0)] + [
        (u, v, n, rng.uniform(-jitter_mm, jitter_mm))
        for u, v, n in oblique_planes
    ]

    views = []
    for u, v, n, offset_mm in planes:
        shifted_center = center_vox + (offset_mm * n) / spacing_arr

        view = extract_oblique_slice(
            volume=volume,
            center_vox=shifted_center,
            u=u,
            v=v,
            spacing=spacing_arr,
            out_spacing=1.0,
            out_shape=(224, 224),
            cval=cval_raw,
        )
        views.append(view * slope + intercept)

    np.save(out_file, np.rint(np.stack(views, axis=0)).astype(np.int16))
    return 0
    
if __name__ == '__main__':
    already_downloaded = np.array([
        el.name.replace(".npy", ".nii.gz") for el in OUT_DIR.rglob("*.npy")
        ])

    data = pd.read_csv(
        'lejepa-medical-representation-learning/data/ct-rate/train_predicted_labels.csv'
    )
    data = data[~data['VolumeName'].isin(already_downloaded)]
    
    emphysema_scans = data[data["Emphysema"] == 1]['VolumeName']
    class_len = emphysema_scans.shape[0]
    
    rest_scans = data[data["Emphysema"] == 0]['VolumeName']
    rest_scans = list(np.random.choice(rest_scans, class_len, replace=False))
    
    scans = rest_scans + list(emphysema_scans)
    
    run_download(prepare_emphysema_views, scans)