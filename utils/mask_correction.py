import numpy as np
import rasterio
from utils.index_utils import compute_ndsi_ndwi
from utils.visualization import visualize_raw_and_mask

def correct_mask_ndsi_ndwi(raw_image_path, mask_path, output_path):
    with rasterio.open(raw_image_path) as src:
        red = src.read(3).astype(np.float32)
        green = src.read(2).astype(np.float32)
        blue = src.read(1).astype(np.float32)
        nir = src.read(4).astype(np.float32)
        swir1 = src.read(5).astype(np.float32)
        profile = src.profile

    if red.max() > 1:
        red /= 255.0
        green /= 255.0
        blue /= 255.0
        nir /= 255.0
        swir1 /= 255.0

    ndsi, ndwi = compute_ndsi_ndwi(green, nir, swir1)

    with rasterio.open(mask_path) as msk_src:
        mask_rgb = np.transpose(msk_src.read().astype(np.uint8), (1, 2, 0))
        mask_profile = msk_src.profile

    mask = np.zeros(mask_rgb.shape[:2], dtype=np.uint8)
    mask[mask_rgb[:, :, 0] == 255] = 2  # Cloud
    mask[(mask_rgb[:, :, 2] == 255) & (mask != 2)] = 1  # Water

    original = mask.copy()
    is_ice = (ndsi > 0.4) & (ndwi < 0.3)
    is_water = (ndwi > 0.3) & (ndsi < 0.4)
    mask[is_ice] = 0
    mask[(original == 0) & is_water] = 1

    print(f"✅ Cloud pixels removed: {np.sum((original == 2) & (mask == 0))}")
    print(f"✅ Water pixels removed: {np.sum((original == 1) & (mask == 0))}")
    print(f"✅ Water pixels added:   {np.sum((original == 0) & (mask == 1))}")

    corrected_rgb = mask_to_rgb(mask)
    corrected_rgb_to_save = np.transpose(corrected_rgb, (2, 0, 1))
    mask_profile.update(count=3, dtype='uint8')

    with rasterio.open(output_path, 'w', **mask_profile) as dst:
        dst.write(corrected_rgb_to_save)

    print(f"💾 Saved corrected mask to {output_path}")
    return corrected_rgb


def mask_to_rgb(mask_arr):
    rgb = np.zeros((*mask_arr.shape, 3), dtype=np.uint8)
    rgb[mask_arr == 1, 2] = 255  # Blue = water
    rgb[mask_arr == 2, 0] = 255  # Red = cloud
    return rgb
