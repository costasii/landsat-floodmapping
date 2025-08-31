import os
import rasterio
import numpy as np
from glob import glob

def trim_to_rgb_nir(tiff_path):
    """
    Reads only RGB (B04, B03, B02) and NIR (B05) bands from a Landsat image.
    Returns the processed array and updated profile.
    """
    with rasterio.open(tiff_path) as src:
        selected_bands = [3, 2, 1, 4]  # R, G, B, NIR
        data = src.read(selected_bands)
        profile = src.profile

    # Convert to uint8 (assuming values in [0, 255])
    data = np.clip(data, 0, 255).astype('uint8')
    profile.update(count=4, dtype='uint8')

    return data, profile


def batch_trim_landsat_rgb_nir(base_dir):
    """
    Iterates through all raw Landsat folders and overwrites response.tiff
    with a 4-band image: R, G, B, NIR.
    """
    raw_dirs = glob(os.path.join(base_dir, "*_raw"))

    for raw_dir in raw_dirs:
        for subfolder in os.listdir(raw_dir):
            subfolder_path = os.path.join(raw_dir, subfolder)
            if not os.path.isdir(subfolder_path):
                continue

            try:
                tiff_path = glob(os.path.join(subfolder_path, '*', 'response.tiff'))[0]
                data, profile = trim_to_rgb_nir(tiff_path)

                with rasterio.open(tiff_path, 'w', **profile) as dst:
                    dst.write(data)

                print(f"✅ Updated: {tiff_path}")

            except Exception as e:
                print(f"❌ Failed to process {subfolder_path}: {e}")
