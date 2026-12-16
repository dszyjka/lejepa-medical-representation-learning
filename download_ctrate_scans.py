import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
print(f'xet: {os.environ.get("HF_HUB_DISABLE_XET")}')

import numpy as np
from pathlib import Path
import SimpleITK as sitk
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from tqdm import tqdm
from ctrate_download_handler import run_download


OUT_DIR = Path('/DATA512/ct-rate/cardiomegaly-views')
OUT_DIR.mkdir(parents=True, exist_ok=True)

metadata = pd.read_csv('/DATA512/ct-rate/train_metadata.csv')
meta_idx = metadata.set_index('VolumeName')

seg_path = Path('/DATA512/ct-rate/dataset/ts_seg/ts_total/train_fixed/')

def prepare_cardiomegaly_views(seg_path, img, filename, meta_idx):
    out_file = OUT_DIR / f"{filename.removesuffix('.nii.gz')}.npy"
    if out_file.exists():
        return 1
    
    parts = filename.split('_')
    patient_id = f'{parts[0]}_{parts[1]}'
    sub = f'{patient_id}_{parts[2]}'
    
    seg = sitk.GetArrayFromImage(sitk.ReadImage(str(seg_path)))
    
    heart_area = np.count_nonzero(seg == 51, axis=(1, 2))
    heart_indices = np.where(heart_area > 0)[0]
    
    if len(heart_indices) == 0:
        return 2
    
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
    
    # img_path = f'/DATA512/ct-rate/dataset/train/{patient_id}/{sub}/{filename}'
    # img = sitk.GetArrayFromImage(sitk.ReadImage(str(img_path)))
    row = meta_idx.loc[filename]
    slope, intercept = float(row.RescaleSlope), float(row.RescaleIntercept)
    
    slices_hu = (img[z_idx] * slope + intercept).astype(np.float16)
    
    np.save(out_file, slices_hu)

if __name__ == '__main__': 
    disable_progress_bars()
    hf_token = os.environ.get("HF_TOKEN")

    downloded_views_path = Path("/DATA512/ct-rate/cardiomegaly-views")
    already_downloaded = np.array([
        el.name.replace(".npy", ".nii.gz") for el in downloded_views_path.rglob("*.npy")
        ])
    
    data = pd.read_csv('/DATA512/ct-rate/train_predicted_labels.csv')
    data = data[~data['VolumeName'].isin(already_downloaded)]
    
    cardiomegaly_scans = data[data['Cardiomegaly'] == 1]
    rest_scans = data[data['Cardiomegaly'] == 0]

    np.random.seed(42)

    arr = rest_scans['VolumeName']
    random_rest_scans = list(np.random.choice(arr, 500, replace=False))

    arr = cardiomegaly_scans['VolumeName']
    random_cardiomegaly_volumes = list(np.random.choice(arr, 500, replace=False))

    scans = random_cardiomegaly_volumes + random_rest_scans

    run_download(prepare_cardiomegaly_views, scans)