import os
from glob import glob
from utils.geo_utils import get_coords_from_tiff, get_max_elevation
from utils.visualization import visualize_raw_and_mask
from utils.mask_correction import correct_mask_ndsi_ndwi

def manual_review_landsat(base_dir):
    for mask_folder in glob(os.path.join(base_dir, '*_masks')):
        raw_folder = mask_folder.replace('_masks', '_raw')

        for subfolder in os.listdir(mask_folder):
            mask_sub = os.path.join(mask_folder, subfolder)
            raw_sub = os.path.join(raw_folder, subfolder)

            if not os.path.isdir(mask_sub): continue

            try:
                mask_random = glob(os.path.join(mask_sub, '*', 'response.tiff'))[0]
                raw_random = glob(os.path.join(raw_sub, '*', 'response.tiff'))[0]
            except IndexError:
                continue

            lat, lon = get_coords_from_tiff(raw_random)
            elevation = get_max_elevation(lat, lon)

            visualize_raw_and_mask(raw_random, mask_random)
            print(f"\n📍 Coords: ({lat:.4f}, {lon:.4f}), Elev: {elevation} m")
            print(f"🖼️ Mask: {mask_random}")
            print(f"🖼️ Raw:  {raw_random}")

            input_func(raw_random, mask_random)


def input_func(raw, mask):
    user_input = input("Press [Enter] to skip or type 'c' to correct ice/snow: ")
    if user_input.strip().lower() == 'c':
        correct_mask_ndsi_ndwi(raw, mask, mask)
        print("✅ Mask corrected and saved.")
        visualize_raw_and_mask(raw, mask)
    else:
        print("⏩ Skipped.")
