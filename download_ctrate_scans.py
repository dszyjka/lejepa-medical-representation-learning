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


OUT_DIR = Path('/DATA512/ct-rate/cardiomegaly-views')
OUT_DIR.mkdir(parents=True, exist_ok=True)

metadata = pd.read_csv('/DATA512/ct-rate/train_metadata.csv')
meta_idx = metadata.set_index('VolumeName')

seg_path = Path('/DATA512/ct-rate/dataset/ts_seg/ts_total/train_fixed/')

def get_from_hf(name, hf_token, directory_name, repo_id):
    folder1 = name.split('_')[0]
    folder2 = name.split('_')[1]
    folder = folder1 + '_' + folder2
    folder3 = name.split('_')[2]
    subfolder = folder + '_' + folder3
    subfolder = directory_name + folder + '/' + subfolder

    subfolder_ts = os.path.join('dataset/ts_seg/ts_total/train_fixed',folder,folder+"_"+folder3)
    paths = []
    for subfolder_ in [subfolder,subfolder_ts]:
        path = hf_hub_download(repo_id=repo_id,
                    repo_type='dataset',
                    token=hf_token,
                    subfolder=subfolder_,
                    filename=name,
                    local_dir='/DATA512/ct-rate',
                    )
        paths.append(path)
    return paths

def check_scan_correctness(img_np, threshold=10):
    first = np.mean(np.mean(img_np[::2,...],axis=1), axis=1)
    second = np.mean(np.mean(img_np[1::2,...],axis=1), axis=1)

    min_len = min(first.shape[0], second.shape[0])

    diff = np.abs(first[:min_len] - second[:min_len])
    diff = np.percentile(diff, 95)

    if diff > threshold:
        return False
    return True

def prepare_view(seg_path, img, filename, meta_idx):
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

def delete_file(file):
    if os.path.exists(file):
        os.remove(file)
        return True
    return False

def process_scan(scan, hf_token, file_lock):
    repo_id = "ibrahimhamamci/CT-RATE"
    directory_name = "dataset/train/"
    # directory_name = "dataset/test"

    status = "Ok"
    img = None
    paths = [None] * 2

    try:
        paths = get_from_hf(scan, hf_token, directory_name, repo_id)
        img = sitk.ReadImage(paths[0])
        img = sitk.GetArrayFromImage(img)

        if not check_scan_correctness(img):
            # print(f'Scan: {scan} is probably incorrect - must be verified')
            with file_lock:
                with open('/DATA512/dszyjka/scans-to-verify.txt', 'a') as f:
                    f.write(f'{scan}\n')
                    f.flush()
            status = "incorrect"

        prepare_view(paths[1], img, scan, meta_idx)
      
    except Exception as e:
        # print(f'Error downloading file {scan}: {e}')
        status = "error"

    finally:
        del img
        delete_file(paths[0])
        delete_file(paths[1])

    return scan, status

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

    incorrect_count = 0
    error_count = 0

    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(
                process_scan, scan, hf_token, lock
            ): scan
            for scan in scans
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="Views creator"):
                scan_name, status = future.result()
                if status == "incorrect":
                    incorrect_count += 1
                    tqdm.write(f"[TO VERIFY] {scan_name}")
                elif status.startswith("error"):
                    error_count += 1
                    tqdm.write(f"[ERROR] {scan_name} -> {status}")
                else:
                    tqdm.write(f"[OK] View from {scan_name} made with no problems and warnings")
