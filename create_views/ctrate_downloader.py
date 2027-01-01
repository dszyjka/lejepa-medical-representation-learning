import numpy as np
from pathlib import Path
import SimpleITK as sitk
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from tqdm import tqdm
import os
import gc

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

def process_scan(scan, hf_token, file_lock, prepare_views_func, pass_volume_as_path=False):
    repo_id = "ibrahimhamamci/CT-RATE"
    directory_name = "dataset/train/"
    # directory_name = "dataset/test"
    
    metadata = pd.read_csv('/DATA512/ct-rate/train_metadata.csv')
    meta_idx = metadata.set_index('VolumeName')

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
        elif pass_volume_as_path:
            prepare_views_func(paths[1], paths[0], scan, meta_idx)
        else:
            prepare_views_func(paths[1], img, scan, meta_idx)
      
    except Exception as e:
        # print(f'Error downloading file {scan}: {e}')
        status = "error"

    finally:
        delete_file(paths[0])
        delete_file(paths[1])
        del img
        gc.collect()

    return scan, status

def delete_file(file):
    if file is not None and os.path.exists(file):
        os.remove(file)
        return True
    return False

def run_download(prepare_views, scans, pass_volume_as_path=False):
    disable_progress_bars()
    hf_token = os.environ.get("HF_TOKEN")
    
    incorrect_count = 0
    error_count = 0

    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(
                process_scan, scan, hf_token, lock, prepare_views, pass_volume_as_path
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


    print('DOWNLOAD DONE')