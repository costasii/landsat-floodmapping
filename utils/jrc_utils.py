import os
import numpy as np
import rasterio
import ee
from glob import glob
from rasterio.warp import reproject, Resampling

# ---------- EARTH ENGINE EXPORT ----------

def get_bbox_from_tiff(tiff_path):
    with rasterio.open(tiff_path) as src:
        bounds = src.bounds
    return bounds.left, bounds.bottom, bounds.right, bounds.top


def export_jrc_patch(minx, miny, maxx, maxy, file_name, project_id):
    ee.Initialize(project=project_id)
    aoi = ee.Geometry.BBox(minx, miny, maxx, maxy)
    jrc = ee.Image("JRC/GSW1_3/GlobalSurfaceWater")
    water = jrc.select('occurrence').gte(50).clip(aoi)

    task = ee.batch.Export.image.toDrive(
        image=water,
        description=file_name,
        folder='GEE_JRC_EXPORTS',
        fileNamePrefix=file_name,
        region=aoi,
        scale=30,
        crs='EPSG:4326',
        maxPixels=1e8
    )
    task.start()
    print(f"✅ Export started for {file_name}")


def batch_export_jrc_from_masks(mask_root_folder, project_id):
    search_pattern = os.path.join(mask_root_folder, 'data_Q*_202*_masks', '*', '*', 'response.tiff')
    mask_paths = glob(search_pattern)

    for mask_path in mask_paths:
        try:
            random_folder = os.path.dirname(mask_path)
            informative_folder = os.path.basename(os.path.dirname(random_folder))
            dataset_folder = os.path.basename(os.path.dirname(os.path.dirname(random_folder)))
            quarter_year = dataset_folder.replace('data_', '').replace('_masks', '')

            file_name = f"{quarter_year}_{informative_folder}"
            minx, miny, maxx, maxy = get_bbox_from_tiff(mask_path)
            export_jrc_patch(minx, miny, maxx, maxy, file_name, project_id)

        except Exception as e:
            print(f"❌ Failed to export JRC for {mask_path}: {e}")


def batch_export_jrc_from_custom_masks(mask_root_folder, project_id):
    for entry in os.listdir(mask_root_folder):
        if not entry.startswith("data_Q") and entry.endswith("_masks"):
            folder_path = os.path.join(mask_root_folder, entry)
            if not os.path.isdir(folder_path):
                continue

            search_pattern = os.path.join(folder_path, '*', '*', 'response.tiff')
            mask_paths = glob(search_pattern)

            for mask_path in mask_paths:
                try:
                    random_folder = os.path.dirname(mask_path)
                    informative_folder = os.path.basename(os.path.dirname(random_folder))
                    dataset_folder = os.path.basename(os.path.dirname(os.path.dirname(random_folder)))

                    file_name = f"{dataset_folder.replace('_masks', '')}_{informative_folder}"
                    minx, miny, maxx, maxy = get_bbox_from_tiff(mask_path)
                    export_jrc_patch(minx, miny, maxx, maxy, file_name, project_id)

                except Exception as e:
                    print(f"❌ Failed to export JRC for {mask_path}: {e}")

# ---------- LOCAL CORRECTION ----------

def correct_mask_with_jrc_local(mask_path, jrc_patch_path, output_path):
    with rasterio.open(mask_path) as mask_src, rasterio.open(jrc_patch_path) as jrc_src:
        cloud_band = mask_src.read(1)
        water_band = mask_src.read(3)

        cloud_mask = (cloud_band == 255)
        water_mask = (water_band == 255)

        mask = np.zeros_like(cloud_band, dtype=np.uint8)
        mask[cloud_mask] = 2
        mask[~cloud_mask & water_mask] = 1

        profile = mask_src.profile
        profile.update(count=1, dtype=np.uint8)
        transform = mask_src.transform
        crs = mask_src.crs
        shape_ = mask.shape

        jrc_data = jrc_src.read(1)
        jrc_resampled = np.zeros(shape_, dtype=np.uint8)

        reproject(
            source=jrc_data,
            destination=jrc_resampled,
            src_transform=jrc_src.transform,
            src_crs=jrc_src.crs,
            dst_transform=transform,
            dst_crs=crs,
            resampling=Resampling.nearest
        )

        corrected = mask.copy()
        added_water = (mask == 0) & (jrc_resampled == 1)
        corrected[added_water] = 1

        print(f"✅ Water pixels added: {np.sum(added_water)}")

        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(corrected, 1)

        print(f"✅ Corrected mask saved to: {output_path}")


def batch_correct_masks_with_local_jrc(mask_root_folder, jrc_patch_folder):
    mask_paths = glob(os.path.join(mask_root_folder, 'data_Q*_202*_masks', '*', '*', 'response.tiff'))

    for mask_path in mask_paths:
        random_folder = os.path.dirname(mask_path)
        informative_folder = os.path.basename(os.path.dirname(random_folder))
        parent_folder = os.path.basename(os.path.dirname(os.path.dirname(random_folder)))
        quarter_year = parent_folder.replace('data_', '').replace('_masks', '')

        jrc_file_name = f"{quarter_year}_{informative_folder}.tif"
        jrc_path = os.path.join(jrc_patch_folder, jrc_file_name)
        output_path = os.path.join(random_folder, "corrected_response.tiff")

        if not os.path.exists(jrc_path):
            print(f"⚠️ Skipping {jrc_file_name} — JRC patch not found.")
            continue

        try:
            correct_mask_with_jrc_local(mask_path, jrc_path, output_path)
        except Exception as e:
            print(f"❌ Failed to correct {informative_folder}: {e}")
