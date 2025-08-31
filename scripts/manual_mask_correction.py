from utils.manual_review_masks import manual_review_landsat

if __name__ == "__main__":
    print("📂 Starting manual Landsat mask correction workflow...")
    manual_review_landsat("data/processed/LANDSAT_OT_L2")
