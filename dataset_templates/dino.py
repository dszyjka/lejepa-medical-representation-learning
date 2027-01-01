from dataset_templates.handlers import window_ct
from torch.utils.data import Dataset
import numpy as np
import torch
import torch.nn.functional as F
import albumentations as A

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
                A.RandomBrightnessContrast(
                    brightness_limit=0.1,
                    contrast_limit=0.1, 
                    p=0.5
                ),
                A.GaussNoise(std_range=(0.01, 0.04), p=0.3),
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