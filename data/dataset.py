import os
from torch.utils.data import Dataset
import rasterio
import torch
import numpy as np
from glob import glob

class LandsatTileDataset(Dataset):
    def __init__(self, folder_paths, transform=None):
        self.samples = []
        for folder in folder_paths:
            tile_paths = glob(os.path.join(folder, "rgb_nir_*.tif"))
            for img_path in tile_paths:
                tile_id = os.path.basename(img_path).replace("rgb_nir_", "").replace(".tif", "")
                mask_path = os.path.join(folder, f"mask_{tile_id}.tif")
                if os.path.exists(mask_path):
                    self.samples.append((img_path, mask_path))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        with rasterio.open(img_path) as src:
            img = src.read().astype(np.float32) / 255.0

        with rasterio.open(mask_path) as src:
            mask = src.read(1).astype(np.int64)

        img_tensor = torch.from_numpy(img).float()
        mask_tensor = torch.from_numpy(mask).long()

        if self.transform:
            img_tensor, mask_tensor = self.transform(img_tensor, mask_tensor)

        return img_tensor, mask_tensor
