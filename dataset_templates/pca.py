from torch.utils.data import Dataset
import torch
import torch.nn.functional as F
import numpy as np
from dataset_templates.handlers import window_ct

class PCADataset(Dataset):
    def __init__(
        self,
        scan_paths,
        labels,
        V=3,
        target_size=(512, 512),
        pca=None,
        window=(40, 400)
    ):
        self.scan_paths = scan_paths
        self.labels = labels
        self.V = V
        self.target_size = target_size
        self.pca = pca
        self.wl=window[0]
        self.ww=window[1]

    def __getitem__(self, index: int):
        path = self.scan_paths[index]
        label = int(self.labels[index])

        slices = np.load(path)[:self.V].astype(np.float32)
        windowed = window_ct(slices, wl=40, ww=400).astype(np.float32)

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

    def __len__(self):
        return len(self.scan_paths)
