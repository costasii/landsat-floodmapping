import os
import numpy as np
import random

from utils.sentinelhub_requests import get_landsat, get_landsat_masks
from utils.sampling import generate_random_bbox, tile_at_min_cc_landsat
from utils.sentinelhub_config import get_config

def download_landsat_image_mask(
    quarter,
    num_images_per_q,
    from_date,
    to_date,
    aoi,
    config,
    data_collection,
    data_path="data/processed/LANDSAT_OT_L2"
):
    """
    Downloads Landsat images and corresponding masks for a given AOI and time period.
    """
    config = get_config()
    AOI_Polygon = aoi
    SIZE = (684, 684)
    img_counter = 0  # to number folders sequentially

    data_folder = f'data_{quarter}_raw'
    mask_folder = f'data_{quarter}_masks'

    while num_images_per_q > 0:
        maxcc = 0.5

        # Get usable tile date
        random_bbox = generate_random_bbox(AOI_Polygon, bbox_size=0.3)
        list_of_available_times = tile_at_min_cc_landsat(
            random_bbox,
            from_date,
            to_date,
            data_collection=data_collection,
            cloud_coverage_max=maxcc,
            config=config
        )

        # Retry if no images found
        retry_count = 0
        while len(list_of_available_times) == 0:
            retry_count += 1
            if retry_count > 10:
                print("⚠️ Too many retries — skipping this sample")
                return
            random_bbox = generate_random_bbox(AOI_Polygon, bbox_size=0.3)
            list_of_available_times = tile_at_min_cc_landsat(
                random_bbox,
                from_date,
                to_date,
                data_collection=data_collection,
                cloud_coverage_max=maxcc,
                config=config
            )

        # Randomly select a valid date
        date_of_image = random.choice(list_of_available_times)

        folder_suffix = f"{quarter}_{img_counter:02d}_{random.randint(1000, 9999)}"
        raw_folder_path = os.path.join(data_path, data_folder, folder_suffix)
        mask_folder_path = os.path.join(data_path, mask_folder, folder_suffix)

        # Download image
        image_to_save = get_landsat(
            random_bbox, SIZE, raw_folder_path,
            time_interval=(date_of_image, date_of_image),
            data_collection=data_collection,
            config=config
        )

        image_data = image_to_save.get_data()
        data_mask = image_data[-1]

        # Check for invalid pixels
        nodata_percentage = np.sum(data_mask == 0) / data_mask.size * 100
        print(f"📉 NoData %: {nodata_percentage:.2f}%")

        if nodata_percentage > 10:
            print("⏭ Skipping due to too many invalid pixels")
            continue

        # Generate and validate mask
        generated_mask = get_landsat_masks(
            random_bbox, SIZE, mask_folder_path,
            time_interval=(date_of_image, date_of_image),
            data_collection=data_collection,
            config=config
        )

        mask_data = generated_mask.get_data()
        cloud_band = mask_data[0]
        cloud_pixels = (cloud_band == 255)
        cloud_coverage = np.count_nonzero(cloud_pixels) / cloud_band.size * 100
        print(f"☁️ Cloud %: {cloud_coverage:.2f}%")

        if cloud_coverage > 40:
            print("⏭ Skipping due to high cloud cover")
            continue

        # Save image and mask
        image_to_save.save_data()
        generated_mask.save_data()
        num_images_per_q -= 1
        img_counter += 1

        print(f"✅ Saved {folder_suffix}")
