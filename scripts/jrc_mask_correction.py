from utils.jrc_utils import (
    batch_export_jrc_from_masks,
    batch_export_jrc_from_custom_masks,
    batch_correct_masks_with_local_jrc
)

if __name__ == "__main__":
    # Set paths and project ID
    root_folder = "data/processed/LANDSAT_OT_L2"
    jrc_folder = "data/GEE_JRC_EXPORTS"
    project_id = "ds-project-460918"

    # 1. Export JRC water patches from Earth Engine
    print("🚀 Exporting JRC patches from Earth Engine...")
    batch_export_jrc_from_masks(root_folder, project_id=project_id)
    batch_export_jrc_from_custom_masks(root_folder, project_id=project_id)

    # 2. Apply corrections locally using JRC maps
    print("🔧 Correcting masks using downloaded JRC patches...")
    batch_correct_masks_with_local_jrc(root_folder, jrc_patch_folder=jrc_folder)
