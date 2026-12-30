import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler
from pathlib import Path
from torch import nn
import albumentations as A
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.decomposition import PCA
from PCA_LeJEPA_comparison_2D import ConvNextEncoder, SIGReg
import gc
import pickle
import subprocess
import cv2
from train_funcs import (
    evaluate_test_set,
    train_model,
    train_LeJEPA,
    evaluate_LeJEPA
)

def window_ct(hu_slices, wl, ww):
    low = wl - (ww / 2)
    high = wl + (ww / 2)
    clipped = np.clip(hu_slices, low, high)
    return (clipped - low) / (high - low)

def clear_gpu():
    gc.collect()
    torch.cuda.empty_cache()

class DinoEmphysema(nn.Module):
    def __init__(self, model_name, use_patches=True, linear_probe=True):
        super().__init__()
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        self.backbone = torch.hub.load('facebookresearch/dinov2', model_name)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        
        self.use_patches = use_patches
        
        in_dim = self.backbone.embed_dim * 2 if \
            self.use_patches else self.backbone.embed_dim
        
        if linear_probe:
            self.probe = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, 1)
            )
        else:
            self.probe = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, 64),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(64, 1)
            )
            
    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self
    
    def forward(self, x: torch.Tensor):
        B, V, _, H, W = x.shape
        x = x.reshape(B * V, 1, H, W).expand(-1, 3, -1, -1)
        x = (x - self.imagenet_mean) / self.imagenet_std
        amp_dtype = torch.bfloat16 if \
            (x.is_cuda and torch.cuda.is_bf16_supported()) \
            else torch.float32
        
        with torch.no_grad(), torch.amp.autocast(
            device_type=x.device.type, dtype=amp_dtype, enabled=(
                amp_dtype == torch.bfloat16)
        ):
            feats = self.backbone.forward_features(x)
            cls_token = F.normalize(feats['x_norm_clstoken'].float(), p=2, dim=1)
            
            if self.use_patches:
                patch_mean = feats['x_norm_patchtokens'].float().mean(dim=1)
                patch_mean = F.normalize(patch_mean, p=2, dim=-1)
                outputs = torch.cat([cls_token, patch_mean], dim=-1)
            else:
                outputs = cls_token
                
        outputs = outputs.view(B, V, -1).mean(dim=1)
        return self.probe(outputs).squeeze(-1)
        
class DinoDataset(Dataset):
    def __init__(self, scan_paths, labels, transform=False):
        super().__init__()
        self.scan_paths = scan_paths
        self.labels = labels
        if transform:
            self.transform = A.Compose([
                A.Affine(
                    scale=(0.8, 1.2),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-10, 10),
                    border_mode=0,
                    p=0.5,
                ),
                #A.RandomBrightnessContrast(
                #    brightness_limit=0.1,
                #    contrast_limit=0.1, 
                #    p=0.5
                #),
                #A.GaussNoise(std_range=(0.01, 0.04), p=0.3),
            ])
        else:
            self.transform = None

    def process_slices_for_dino(self, window_vhw, target_size=(224, 224)):
        tensor = torch.from_numpy(window_vhw).unsqueeze(1)
        tensor = F.interpolate(
            tensor,
            target_size,
            mode="bilinear",
            align_corners=False,
            antialias=True
        )
        return tensor
    
    def __getitem__(self, index):
        path = self.scan_paths[index]
        label = self.labels[index]
        
        slices = np.load(path).astype(np.float32)
        windowed = window_ct(slices, -600, 1500).astype(np.float32)
        
        if self.transform:
            hwc = np.transpose(windowed, axes=(1, 2, 0))
            hwc = self.transform(image=hwc)['image']
            windowed = np.clip(np.transpose(hwc, axes=(2, 0, 1)), 0.0, 1.0)
            
        tensor = self.process_slices_for_dino(windowed, target_size=(224, 224))

        indices = torch.randperm(tensor.shape[0], device=tensor.device)
        tensor = tensor[indices]
        
        return tensor, label
    
    def __len__(self):
        return len(self.scan_paths)
    
class GoodViews(Dataset):
    def __init__(self, scan_paths, labels, target_size=(224, 224), transform=False):
        self.scan_paths = scan_paths
        self.labels = labels
        self.target_size = target_size
        if transform:
            self.transform = A.Compose([
                A.Affine(
                    scale=(0.8, 1.2),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-10, 10),
                    border_mode=0,
                    p=0.5,
                ),
                #A.RandomBrightnessContrast(
                #    brightness_limit=0.1,
                #    contrast_limit=0.1, 
                #    p=0.5
                #),
                #A.GaussNoise(std_range=(0.01, 0.04), p=0.3),
                A.Resize(height=target_size[0], width=target_size[1], interpolation=cv2.INTER_AREA),
            ])
        else:
            self.transform = A.Compose([
                A.Resize(height=target_size[0], width=target_size[1], interpolation=cv2.INTER_AREA),
            ])
        
    def __getitem__(self, index):
        path = self.scan_paths[index]
        label = self.labels[index]

        views = np.load(path).astype(np.float32)
        views = views[np.random.permutation(views.shape[0])]

        windowed = window_ct(views, -600, 1500).astype(np.float32)
        
        if self.transform:
            hwc = np.transpose(windowed, axes=(1, 2, 0))
            hwc = self.transform(image=hwc)['image']
            windowed = np.clip(np.transpose(hwc, axes=(2, 0, 1)), 0.0, 1.0)

        views = torch.from_numpy(windowed).unsqueeze(1)
        views = F.interpolate(
            views,
            self.target_size,
            mode="bilinear",
            align_corners=False,
            antialias=True
        )

        mean = views.mean(dim=(1,2,3), keepdim=True)
        std = views.std(dim=(1,2,3), keepdim=True)
        views = (views - mean) / (std + 1e-6)

        return views, label

    def __len__(self):
        return len(self.scan_paths)
    
class PCADataset(Dataset):
    def __init__(self, scan_paths, labels, target_size=(64, 64)):
        self.scan_paths = scan_paths
        self.labels = labels
        self.target_size = target_size

    def __getitem__(self, index: int):
        path = self.scan_paths[index]
        label = int(self.labels[index])

        views = np.load(path).astype(np.float32)
        views = views[np.random.permutation(views.shape[0])]
        
        windowed = window_ct(views, wl=-600, ww=1500).astype(np.float32)

        views = torch.from_numpy(windowed).unsqueeze(1)
        views = F.interpolate(
            views,
            size=self.target_size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

        mean = views.mean(dim=(1, 2, 3), keepdim=True)
        std = views.std(dim=(1, 2, 3), keepdim=True)
        views = (views - mean) / (std + 1e-6)

        flat_views = views.view(views.size(0), -1)
        return flat_views, label

    def __len__(self) -> int:
        return len(self.scan_paths)
    
class PCAProbe(nn.Module):
    def __init__(self, probe):
        super().__init__()
        self.probe = probe

    def forward(self, x):
        if x.ndim == 3:
            x = x.mean(dim=1)
        return self.probe(x).squeeze(-1)
    
def transform_split_to_tensor_ds(paths, labels, pca, target_size=(64, 64)):
    ds = PCADataset(paths, labels, target_size=target_size)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)

    emb_chunks, y_chunks = [], []
    for flat_views, y_batch in loader:
        B, V, D = flat_views.shape
        emb = pca.transform(flat_views.view(B * V, D).numpy()).astype(np.float32)
        emb_chunks.append(torch.from_numpy(emb).view(B, V, -1))
        y_chunks.append(y_batch)

    return TensorDataset(torch.cat(emb_chunks, dim=0), torch.cat(y_chunks, dim=0))


def prepare_pca_datasets(
    train_paths,
    y_train,
    val_paths,
    y_val,
    test_paths,
    y_test,
    n_components=512,
    target_size=(64, 64),
):
    fit_ds = PCADataset(train_paths, y_train, target_size=target_size)
    fit_loader = DataLoader(fit_ds, batch_size=64, shuffle=False, num_workers=4)

    x_chunks, y_chunks = [], []
    V = None
    for flat_views, y_batch in fit_loader:
        B, V, D = flat_views.shape
        x_chunks.append(flat_views.view(B * V, D).numpy())
        y_chunks.append(y_batch)

    x_train = np.concatenate(x_chunks, axis=0)
    y_train_tensor = torch.cat(y_chunks, dim=0)
    
    del x_chunks, y_chunks
    gc.collect()

    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
    emb_train = pca.fit_transform(x_train).astype(np.float32)
    
    del x_train
    gc.collect()

    print(
        f"Explained variance ({n_components} components): "
        f"{pca.explained_variance_ratio_.sum() * 100:.2f}%"
    )

    emb_train_tensor = torch.from_numpy(emb_train).view(-1, V, n_components)
    train_ds = TensorDataset(emb_train_tensor, y_train_tensor)

    val_ds = transform_split_to_tensor_ds(val_paths, y_val, pca, target_size)
    test_ds = transform_split_to_tensor_ds(test_paths, y_test, pca, target_size)

    return train_ds, val_ds, test_ds

def train_dino(
    train_paths,
    y_train,
    val_paths,
    y_val,
    test_paths,
    y_test,
    linear_probe=False
):
    train_dataset = DinoDataset(train_paths, y_train, transform=True)
    train_loader = DataLoader(
        train_dataset,
        num_workers=4,
        persistent_workers=True,
        batch_size=32,
        shuffle=True,
        pin_memory=True
    )

    val_dataset = DinoDataset(val_paths, y_val)
    val_loader = DataLoader(
        val_dataset,
        num_workers=4,
        persistent_workers=True,
        batch_size=32,
        shuffle=False,
        pin_memory=True
    )

    test_dataset = DinoDataset(test_paths, y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        pin_memory=True
    )
    
    clear_gpu()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DinoEmphysema(
        'dinov2_vitb14_reg',
        linear_probe=linear_probe,
        use_patches=True
    ).to(device)

    epochs = 300
    optimizer = torch.optim.AdamW(
        model.probe.parameters(),
        lr=2e-4,
        weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=1e-6
    )
    criterion = nn.BCEWithLogitsLoss()
    
    logging = dict()
    if linear_probe:
        logging['filename'] = 'output/emphysema/logs/DINOv2_linear_probe.txt'
    else:
        logging['filename'] = 'output/emphysema/logs/DINOv2_mlp_probe.txt'
    
    history, best_probe_weights, best_val_auroc = train_model(
        model,
        epochs,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        device,
        logging=logging
    )

    if best_probe_weights is not None:
        model.probe.load_state_dict(best_probe_weights)
        
    all_labels, all_probs = evaluate_test_set(
        model,
        test_loader,
        device,
        class_names=('Healthy', 'Emphysema'),
        draw_plt=False
    )

    if linear_probe:
        filename = 'output/emphysema/results/DINOv2_linear_probe.pkl'
    else:
        filename = 'output/emphysema/results/DINOv2_mlp_probe.pkl'

    with open(filename, 'wb') as file:
        pickle.dump(
            (
                history,
                best_probe_weights,
                best_val_auroc,
                all_labels,
                all_probs
            ),
            file
        )
        
def train_emphysema_with_lejepa(
    train_paths,
    y_train,
    val_paths,
    y_val,
    test_paths,
    y_test,
    linear_probe=False
):
    train_dataset = GoodViews(train_paths, y_train)

    targets = torch.tensor(y_train, dtype=torch.long)
    class_counts = torch.bincount(targets)
    class_weights = 1.0 / class_counts.float()
    sample_weights = class_weights[targets]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        num_workers=4,
        persistent_workers=True,
        batch_size=16,
        #shuffle=True,
        sampler=sampler,
        pin_memory=True,
        drop_last=True
    )

    val_dataset = GoodViews(val_paths, y_val)
    val_loader = DataLoader(
        val_dataset,
        num_workers=4,
        persistent_workers=True,
        batch_size=16,
        shuffle=False,
        pin_memory=True)

    test_dataset = GoodViews(test_paths, y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        pin_memory=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    clear_gpu()
    epochs = 300
    
    net = ConvNextEncoder(proj_dim=16, in_chans=1).to(device)
    sigreg = SIGReg().to(device)
    
    if linear_probe:
        probe = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 1)
        ).to(device)
    else:
        probe = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.GELU(),
            #nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.GELU(),
            #nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.Linear(64, 1)
        ).to(device)
    
    logging = dict()
    
    if linear_probe:
        logging['filename'] = 'output/emphysema/logs/lejepa_linear_probe.txt'
        weights_filename = "output/emphysema/weights/LeJEPA_linear_probe.pth"
        results_filename = 'LeJEPA_linear_probe.pkl'
    else:
        logging['filename'] = 'output/emphysema/logs/lejepa_mlp_probe.txt'
        weights_filename = "output/emphysema/weights/LeJEPA_mlp_probe.pth"
        results_filename = 'LeJEPA_mlp_probe.pkl'

    train_LeJEPA(
        net,
        sigreg,
        probe,
        train_loader,
        val_loader,
        epochs,
        1e-3,
        1e-5,
        0.02,
        weights_filename,
        logging=logging
    )
    
    checkpoint = torch.load(
        weights_filename,
        map_location=device,
        weights_only=True)

    net.load_state_dict(checkpoint["net_state"])
    probe.load_state_dict(checkpoint["probe_state"])

    net.eval()
    probe.eval()
    
    y_probs, y_pred, y_true = evaluate_LeJEPA(
        net,
        probe,
        test_loader,
        device,
        class_names=('Healthy', 'Emphysema'),
        draw_plt=False
    )

    with open(f"output/emphysema/results/{results_filename}", 'wb') as file:
        pickle.dump(
            (y_probs, y_pred, y_true),
            file
        )

def train_pca(train_ds, val_ds, test_ds, linear_probe=False):
    clear_gpu()
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, pin_memory=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    epochs = 100
    
    logging = dict()
    
    if linear_probe:
        probe = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 1)
        ).to(device)
        filename = 'output/emphysema/results/PCA_linear_probe.pkl'
        logging['filename'] = 'output/emphysema/logs/PCA_linear_probe.txt'
    else:
        probe = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 64),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1)
        ).to(device)
        filename = 'output/emphysema/results/PCA_mlp_probe.pkl'
        logging['filename'] = 'output/emphysema/logs/PCA_mlp_probe.txt'

    probe = PCAProbe(probe).to(device)

    optimizer = torch.optim.AdamW(
        probe.parameters(), lr=2e-4, weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    criterion = nn.BCEWithLogitsLoss()

    history, best_probe_weights, best_val_auroc = train_model(
        probe,
        epochs,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        device,
        logging=logging
    )

    if best_probe_weights is not None:
        probe.probe.load_state_dict(best_probe_weights)
        
    test_labels, test_probs = evaluate_test_set(
        probe,
        test_loader,
        device,
        class_names=("Healthy", "Emphysema"),
        draw_plt=False
    )
    
    with open(filename, 'wb') as file:
        pickle.dump(
            (
                history,
                best_probe_weights,
                best_val_auroc,
                test_labels,
                test_probs
            ),
            file
        )

def create_file_paths():
    print('creating paths')
    Path('output/emphysema/results/').mkdir(parents=True, exist_ok=True)
    Path('output/emphysema/weights/').mkdir(parents=True, exist_ok=True)
    Path('output/emphysema/logs/').mkdir(parents=True, exist_ok=True)
    print('created paths')

def push_logs(commit_msg):
    script_path = Path(__file__).parent.parent / "push_logs_to_gh.sh"

    windows_path = script_path.resolve().as_posix()
    wsl_path = "/mnt/" + windows_path[0].lower() + windows_path[2:]

    subprocess.run(
        ["wsl", "bash", wsl_path, commit_msg],
        check=True
    )

def main():
    create_file_paths()
    labels = pd.read_csv(
        '''C:\\Users\\dawid\\OneDrive\\Pulpit\\LeJEPA\
\\lejepa-medical-representation-learning\\data\\ct-rate\
\\train_predicted_labels.csv'''
    )

    scans_path = Path(
        '''C:\\Users\\dawid\\OneDrive\\Pulpit\\LeJEPA\
\\lejepa-medical-representation-learning\\data\\ct-rate\\emphysema-views'''
    )
    scan_paths = sorted(scans_path.rglob('*.npy'))

    patient_ids = []
    y = []
    labels_dict = dict(zip(labels['VolumeName'], labels['Emphysema']))
            
    for el in scan_paths:
        parts = el.name.split('_')
        patient_ids.append(f'{parts[0]}_{parts[1]}')
        
        nii_name = f'{el.stem}.nii.gz'
        y.append(labels_dict[nii_name])

    y_arr = np.array(y)
    
    print(f'Emphysema scans count: {np.sum(y_arr == 1)}')
    print(f'Non emphysema scans count: {np.sum(y_arr == 0)}')
        
    sgkf_test = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_val_idx, test_idx = next(sgkf_test.split(scan_paths, y, patient_ids))
    
    train_val_paths = []
    y_train_val = []
    for i in train_val_idx:
        train_val_paths.append(scan_paths[i])
        y_train_val.append(y[i])
        
    train_val_patients = []
    for i in train_val_idx:
        train_val_patients.append(patient_ids[i])
    
    test_paths = []
    y_test = []
    for i in test_idx:
        test_paths.append(scan_paths[i])
        y_test.append(y[i])
        
    sgkf_val = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(
        sgkf_val.split(train_val_paths, y_train_val, train_val_patients)
    )
    
    train_paths = []
    y_train = []
    for i in train_idx:
        train_paths.append(train_val_paths[i])
        y_train.append(y_train_val[i])
        
    val_paths = []
    y_val = []
    for i in val_idx:
        val_paths.append(train_val_paths[i])
        y_val.append(y_train_val[i])
        
    train_emphysema_with_lejepa(
        train_paths, y_train, val_paths, y_val, test_paths, y_test
    )
    # push_logs('docs: add lejepa training logs')   
    
    train_dino(
        train_paths, y_train, val_paths, y_val, test_paths, y_test, True
    )
    # push_logs('docs: add dinov2 training logs')
        
    train_dino(
        train_paths, y_train, val_paths, y_val, test_paths, y_test
    )
    # push_logs('docs: add dinov2 training logs') 
    
    pca_train_ds, pca_val_ds, pca_test_ds = prepare_pca_datasets(
        train_paths, y_train, val_paths, y_val, test_paths, y_test
    )
    
    train_pca(pca_train_ds, pca_val_ds, pca_test_ds)
    # push_logs('docs: add pca training logs')
    
    train_pca(pca_train_ds, pca_val_ds, pca_test_ds, True)
    # push_logs('docs: add pca training logs')
    del pca_train_ds, pca_val_ds, pca_test_ds
    gc.collect()
    
    train_emphysema_with_lejepa(
        train_paths, y_train, val_paths, y_val, test_paths, y_test, True
    )
    # push_logs('docs: add lejepa training logs')

if __name__ == '__main__':
    main()
    