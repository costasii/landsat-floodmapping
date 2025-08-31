import os
from glob import glob
from utils.resample_utils import crop_and_resample

if __name__ == "__main__":
    dataset_root = "data/processed/LANDSAT_OT_L2"

    for suffix in ["raw", "masks"]:
        search_path = os.path.join(dataset_root, f"*_Q*_{suffix}", "*", "*", "response.tiff")
        all_tiffs = glob(search_path)

        for input_tiff in all_tiffs:
            output_tiff = input_tiff.replace("response.tiff", "resampled_response.tiff")
            resampling = "bilinear" if suffix == "raw" else "near"

            try:
                crop_and_resample(input_tiff, output_tiff, resampling=resampling)
                print(f"✅ Processed: {output_tiff}")
            except Exception as e:
                print(f"❌ Failed for {input_tiff}: {e}")
