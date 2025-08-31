import matplotlib.pyplot as plt
import numpy as np
import rasterio

def visualize_raw_and_mask(raw_path, mask_path):
    with rasterio.open(raw_path) as src:
        rgb = src.read([3, 2, 1])
        rgb = np.transpose(rgb, (1, 2, 0))
        rgb = np.clip(rgb / np.max(rgb), 0, 1)

    with rasterio.open(mask_path) as msrc:
        mask = np.transpose(msrc.read(), (1, 2, 0))

    fig, axs = plt.subplots(2, 1, figsize=(6, 12))
    axs[0].imshow(rgb); axs[0].set_title("Raw Image"); axs[0].axis('off')
    axs[1].imshow(mask); axs[1].set_title("Original Mask"); axs[1].axis('off')
    plt.tight_layout(); plt.show()
