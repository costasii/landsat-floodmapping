import os
import rasterio
from rasterio.windows import Window
import subprocess


def crop_and_resample(input_path, output_path, crop_size=228, target_resolution=4.8828125e-05, resampling="bilinear"):
    """
    Crop the center of the image and resample it to match Sentinel resolution (~10m).
    
    Parameters:
        input_path (str): path to input .tiff file
        output_path (str): path to save the resampled image
        crop_size (int): size of the central crop in pixels (default: 228)
        target_resolution (float): target pixel size in degrees (default: ~10m)
        resampling (str): "bilinear" for images, "near" for masks
    """
    cropped_tmp = input_path.replace(".tiff", "_cropped_temp.tiff")

    # Step 1: Center crop
    with rasterio.open(input_path) as src:
        width, height = src.width, src.height
        left = (width - crop_size) // 2
        top = (height - crop_size) // 2
        window = Window(left, top, crop_size, crop_size)
        transform = src.window_transform(window)
        profile = src.profile
        profile.update({
            "height": crop_size,
            "width": crop_size,
            "transform": transform,
            "count": src.count
        })
        data = src.read(window=window)

    with rasterio.open(cropped_tmp, 'w', **profile) as dst:
        dst.write(data)

    # Step 2: GDAL resample to ~10m resolution
    cmd = [
        "gdalwarp",
        "-tr", str(target_resolution), str(target_resolution),
        "-r", resampling,
        "-co", "COMPRESS=LZW",
        "-co", "TILED=YES",
        "-co", "BLOCKXSIZE=256",
        "-co", "BLOCKYSIZE=256",
        cropped_tmp,
        output_path
    ]

    subprocess.run(cmd, check=True)
    os.remove(cropped_tmp)
