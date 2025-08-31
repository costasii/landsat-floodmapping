from utils.band_utils import batch_trim_landsat_rgb_nir

if __name__ == "__main__":
    dataset_root = "data/processed/LANDSAT_OT_L2"
    print("🔧 Trimming Landsat images to RGB + NIR bands (uint8)...")
    batch_trim_landsat_rgb_nir(dataset_root)
    print("✅ Done.")
