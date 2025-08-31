import rasterio
import numpy as np
import matplotlib.pyplot as plt

def compute_ndsi_ndwi(green, nir, swir1):
    ndsi = (green - swir1) / (green + swir1 + 1e-6)
    ndwi = (green - nir) / (green + nir + 1e-6)
    return ndsi, ndwi

def compute_and_plot_ndsi_ndwi(tiff_path):
    with rasterio.open(tiff_path) as src:
        blue = src.read(1).astype(np.float32)
        green = src.read(2).astype(np.float32)
        red = src.read(3).astype(np.float32)
        nir = src.read(4).astype(np.float32)
        swir1 = src.read(5).astype(np.float32)

    if blue.max() <= 255:
        blue /= 255.0
        green /= 255.0
        red /= 255.0
        nir /= 255.0
        swir1 /= 255.0

    ndsi, ndwi = compute_ndsi_ndwi(green, nir, swir1)
    rgb = np.clip(np.stack([red, green, blue], axis=-1), 0, 1)

    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    axs[0].imshow(rgb); axs[0].set_title("Raw RGB"); axs[0].axis('off')
    im1 = axs[1].imshow(ndsi, cmap='Blues', vmin=-1, vmax=1)
    axs[1].set_title("NDSI"); axs[1].axis('off')
    plt.colorbar(im1, ax=axs[1])
    im2 = axs[2].imshow(ndwi, cmap='Greens', vmin=-1, vmax=1)
    axs[2].set_title("NDWI"); axs[2].axis('off')
    plt.colorbar(im2, ax=axs[2])
    plt.tight_layout(); plt.show()

def compute_ndwi(image):
    green = image[1]
    nir = image[3]
    ndwi = (green - nir) / (green + nir + 1e-6)
    return np.clip((ndwi + 1) / 2, 0, 1)  # Normalize to [0, 1]
