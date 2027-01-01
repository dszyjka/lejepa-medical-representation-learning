import torch
import numpy as np
import pandas as pd
from torch import nn
from torch.utils.data import Dataset, DataLoader

class LeJEPA3DClf(nn.Module):
    def __init__(self):
        super().__init__()

class Lungs3DDataset(Dataset):
    def __init__(self, volume_paths, labels, local_shape, local_count, transform=False):
        super().__init__()
        self.volume_paths = volume_paths
        self.labels = labels
        self.local_shape = local_shape
        self.local_count = local_count
        if transform:
            self.transform = ...
        else:
            self.transform = None
        
    def _get_bounding_boxes(self, global_shape):
        high = np.array(global_shape) - self.local_shape + 1
        return np.random.randint(0, high, size=(self.local_count, 3))
        
    def __getitem__(self, index):
        path = self.volume_paths[index]
        label = self.labels[index]

        global_view = np.load(path)
        starts = self._get_bounding_boxes(global_view.shape)
        
        lz, ly, lx = self.local_shape
        local_views = torch.stack([
            torch.from_numpy(global_view[z : z + lz, y : y + ly, x : x + lx] 
                for z, y, x in starts)
        ]).unsqueeze(0)
        
        global_view = torch.from_numpy(global_view).unsqueeze(0)
        
        if self.transform is not None:
            global_view = self.transform(global_view)
            local_views = self.transform(local_views)
            
        return {
            'global': global_view,
            'local': local_views,
            'label': torch.tensor(label)
        }
            
        
        
    def __len__(self):
        return len(self.volume_paths)
