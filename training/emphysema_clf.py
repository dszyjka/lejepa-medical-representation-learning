import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from torch import nn
import albumentations as A
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.decomposition import PCA
from PCA_LeJEPA_comparison_2D import ConvNextEncoder, SIGReg
import gc
import pickle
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
                
        return self.probe(outputs).squeeze(-1)
        
class DinoDataset(Dataset):
    imagenet_mean = torch.tensor(
        [0.485, 0.456, 0.406],
        dtype=torch.float32
    ).view(3, 1, 1)
    
    imagenet_std = torch.tensor(
        [0.229, 0.224, 0.225],
        dtype=torch.float32
    ).view(3, 1, 1)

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
                A.RandomBrightnessContrast(
                    brightness_limit=0.1,
                    contrast_limit=0.1, 
                    p=0.5
                ),
                A.GaussNoise(std_range=(0.01, 0.04), p=0.3),
            ])
        else:
            self.transform = None

    def process_slices_for_dino(self, window_hwc, target_size=(224, 224)):
        tensor = torch.from_numpy(window_hwc).unsqueeze(0)
        tensor = F.interpolate(
            tensor,
            target_size,
            mode="bilinear",
            align_corners=False,
            antialias=True
        ).squeeze(0)

        return (tensor - DinoDataset.imagenet_mean) / DinoDataset.imagenet_std

    def __getitem__(self, index):
        path = self.scan_paths[index]
        label = self.labels[index]
        
        slices = np.load(path).astype(np.float32)
        windowed = window_ct(slices, -600, 1500).astype(np.float32)
        
        if self.transform:
            windowed = self.transform(image=windowed)['image']
            windowed = np.clip(windowed, 0.0, 1.0)
            
        tensor = self.process_slices_for_dino(windowed, target_size=(224, 224))
        
        return tensor, label
    
    def __len__(self):
        return len(self.scan_paths)
    
class GoodViews(Dataset):
    def __init__(self, scan_paths, labels, target_size=(224, 224)):
        self.scan_paths = scan_paths
        self.labels = labels
        self.target_size = target_size
        
    def __getitem__(self, index):
        path = self.scan_paths[index]
        label = self.labels[index]

        slices = np.load(path).astype(np.float32)
        windowed = window_ct(slices, -600, 1500).astype(np.float32)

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
    def __init__(
        self,
        scan_paths,
        labels,
        target_size=(224, 224),
        pca = None,
    ):
        self.scan_paths = scan_paths
        self.labels = labels
        self.target_size = target_size
        self.pca = pca

    def __getitem__(self, index: int):
        path = self.scan_paths[index]
        label = int(self.labels[index])

        views = np.load(path).astype(np.float32)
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

        if self.pca is not None:
            emb = self.pca.transform(flat_views.numpy()).astype(np.float32)
            return torch.from_numpy(emb), label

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
        batch_size=128,
        shuffle=True,
        pin_memory=True
    )

    val_dataset = DinoDataset(val_paths, y_val)
    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        pin_memory=True
    )

    test_dataset = DinoDataset(test_paths, y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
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
    
    history, best_probe_weights, best_val_auroc = train_model(
        model,
        epochs,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        device,
    )

    if best_probe_weights is not None:
        model.probe.load_state_dict(best_probe_weights)
        
    all_labels, all_probs = evaluate_test_set(
        model, test_loader, device, threshold=0.5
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
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        pin_memory=True,
        drop_last=True)

    val_dataset = GoodViews(val_paths, y_val)
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        pin_memory=True)

    test_dataset = GoodViews(test_paths, y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        pin_memory=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    clear_gpu()
    epochs = 500
    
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
            nn.Linear(512, 64),
            nn.GELU(),
            nn.Dropout(0.5),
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
        2e-3,
        1e-3,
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
        ('Healthy', 'Emphysema'),
        V=5,
        threshold=0.5
    )

    with open(f"output/emphysema/results/{results_filename}", 'wb') as file:
        pickle.dump(
            (y_probs, y_pred, y_true),
            file
        )
        
def train_pca(
    train_paths,
    y_train,
    val_paths,
    y_val,
    test_paths,
    y_test,
    linear_probe=False
):
    fit_ds = PCADataset(
        train_paths,
        y_train,
        target_size=(64, 64),
        pca=None
    )
    
    fit_loader = DataLoader(
        fit_ds,
        batch_size=len(fit_ds),
        shuffle=True,
        num_workers=4
    )
    
    x_chunks = []
    for flat_views, _ in fit_loader:
        x_chunks.append(flat_views.view(-1, flat_views.size(-1)).numpy())
    
    x_train = np.concatenate(x_chunks, axis=0)
    
    del x_chunks
    gc.collect()
        
    n_components = 512

    pca = PCA(n_components=n_components, svd_solver='randomized')
    pca.fit(x_train)

    del x_train
    gc.collect()

    print(f"Explained variance ({n_components} components): \
{pca.explained_variance_ratio_.sum()*100:.2f}%")

    train_ds = PCADataset(train_paths, y_train, target_size=(64, 64), pca=pca)
    val_ds   = PCADataset(val_paths,   y_val, target_size=(64, 64), pca=pca)
    test_ds  = PCADataset(test_paths,  y_test, target_size=(64, 64), pca=pca)

    train_loader = DataLoader(train_ds, 64, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, 64, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_ds, 64, shuffle=False, pin_memory=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    epochs = 300
    
    if linear_probe:
        probe = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 1)
        ).to(device)
        filename = 'output/emphysema/results/PCA_linear_probe.pkl'
    else:
        probe = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 64),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1)
        ).to(device)
        filename = 'output/emphysema/results/PCA_mlp_probe.pkl'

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
        device
    )

    if best_probe_weights is not None:
        probe.probe.load_state_dict(best_probe_weights)
        
    test_labels, test_probs = evaluate_test_set(
        probe,
        test_loader,
        device,
        threshold=0.5,
        class_names=("Healthy", "Emphysema"),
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
    Path('output/emphysema/results/').mkdir(parents=True, exist_ok=True)
    Path('output/emphysema/weights/').mkdir(parents=True, exist_ok=True)
    Path('output/emphysema/logs/').mkdir(parents=True, exist_ok=True)

def main():
    create_file_paths()
    labels = pd.read_csv('/DATA512/ct-rate/train_predicted_labels.csv')

    scans_path = Path('/DATA512/ct-rate/emphysema-views')
    scan_paths = sorted(scans_path.rglob('*.npy'))

    patient_ids = []
    y = []
    labels_dict = dict(zip(labels['VolumeName'], labels['Emphysema']))
            
    for el in scan_paths:
        parts = el.name.split('_')
        patient_ids.append(f'{parts[0]}_{parts[1]}')
        
        nii_name = f'{el.stem}.nii.gz'
        y.append(labels_dict[nii_name])
        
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
        
    train_pca(
        train_paths, y_train, val_paths, y_val, test_paths, y_test
    )
    
    train_emphysema_with_lejepa(
        train_paths, y_train, val_paths, y_val, test_paths, y_test
    )
    
    train_dino(
        train_paths, y_train, val_paths, y_val, test_paths, y_test
    )
    
    train_pca(
        train_paths, y_train, val_paths, y_val, test_paths, y_test, True
    )
    
    train_emphysema_with_lejepa(
        train_paths, y_train, val_paths, y_val, test_paths, y_test, True
    )
    
    train_dino(
        train_paths, y_train, val_paths, y_val, test_paths, y_test, True
    )

if __name__ == '__main__':
    main()