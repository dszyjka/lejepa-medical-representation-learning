from dataset_templates.handlers import window_ct
from torch.utils.data import Dataset
import numpy as np
import torch
import torch.nn.functional as F
import albumentations as A

class GoodViews(Dataset):
    def __init__(self, scan_paths, labels, window=(-600, 1500), target_size=(224, 224)):
        self.scan_paths = scan_paths
        self.labels = labels
        self.target_size = target_size
        self.wl = window[0]
        self.ww = window[1]
        
    def __getitem__(self, index):
        path = self.scan_paths[index]
        label = self.labels[index]

        views = np.load(path).astype(np.float32)
        views = views[np.random.permutation(views.shape[0])]

        windowed = window_ct(
            views, self.wl, self.ww
        ).astype(np.float32)

        views = torch.from_numpy(windowed).unsqueeze(1)
        views = F.interpolate(
            views,
            self.target_size,
            mode="bilinear",
            align_corners=False,
            antialias=True
        )

        return views, label

    def __len__(self):
        return len(self.scan_paths)
    
class BadViews(Dataset):
    def __init__(self, scan_paths, labels, V, transform=False):
        self.scan_paths = scan_paths
        self.labels = labels
        self.V = V
        self.target_size = (512, 512)
        if transform:
            self.transform = A.Compose([
                A.Affine(
                    scale=(0.5, 1.5),
                    translate_percent=(-0.20, 0.20),
                    rotate=(-10, 10),
                    border_mode=0,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
                A.GaussNoise(std_range=(0.01, 0.04), p=0.3),
            ])
        else:
            self.transform = None

    def window_ct(self, hu_slice, wl, ww):
        low = wl - (ww / 2)
        high = wl + (ww / 2)
        clipped = np.clip(hu_slice, low, high)
        return (clipped - low) / (high - low)

    def __getitem__(self, index):
        path = self.scan_paths[index]
        name = path.name
        name = name.replace('.npy', '.nii.gz')

        label = self.labels[index]

        original = np.load(path)[0].astype(np.float32)
        windowed = self.window_ct(original, 40, 400).astype(np.float32)
        view = torch.tensor(windowed)
        aug_views = []

        if self.transform:
            aug_views = [
                torch.tensor(self.transform(image=windowed)['image'])
                for _ in range(self.V - 1)
            ]

        views = torch.stack([view, *aug_views], dim=0).unsqueeze(1)
        views = F.interpolate(views,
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
