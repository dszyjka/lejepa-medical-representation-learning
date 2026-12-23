from pathlib import Path
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm
import pandas as pd
import gc

OUT_DIR = Path('/DATA512/ct-rate/cardiomegaly-views')
OUT_DIR.mkdir(parents=True, exist_ok=True)

metadata = pd.read_csv('/DATA512/ct-rate/train_metadata.csv')
meta_idx = metadata.set_index('VolumeName')

seg_path = Path('/DATA512/ct-rate/dataset/ts_seg/ts_total/train_fixed/')

for el in tqdm(list(seg_path.rglob('*.nii.gz'))):
    name = el.name

    out_file = OUT_DIR / f"{name.removesuffix('.nii.gz')}.npy"
    if out_file.exists():
        continue

    parts = name.split('_')
    patient_id = f'{parts[0]}_{parts[1]}'
    sub = f'{patient_id}_{parts[2]}'

    seg = sitk.GetArrayFromImage(sitk.ReadImage(str(el)))

    heart_area = np.count_nonzero(seg == 51, axis=(1, 2))
    heart_indices = np.where(heart_area > 0)[0]

    if len(heart_indices) == 0:
        continue

    heart_max = int(np.argmax(heart_area))
    heart_span = int(heart_indices[-1] - heart_indices[0])
    offset = max(1, int(heart_span * 0.05))
    max_z = seg.shape[0] - 1

    z_idx = [
        heart_max,
        int(np.clip(heart_max + offset, 0, max_z)),
        int(np.clip(heart_max - offset, 0, max_z)),
    ]

    del seg
    gc.collect()

    img_path = f'/DATA512/ct-rate/dataset/train/{patient_id}/{sub}/{name}'
    img = sitk.GetArrayFromImage(sitk.ReadImage(img_path))
    row = meta_idx.loc[name]
    slope, intercept = float(row.RescaleSlope), float(row.RescaleIntercept)

    slices_hu = (img[z_idx] * slope + intercept).astype(np.float16)

    del img
    gc.collect()

    np.save(out_file, slices_hu)