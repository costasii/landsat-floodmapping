import os
import random
from pathlib import Path

from utils.aoi_utils import read_get_aoi_polygon
from utils.sentinelhub_config import get_config
from scripts.download_landsat_image_mask import download_landsat_image_mask  # your existing function

# Set root data directory
DATA_ROOT = "data/processed/LANDSAT_OT_L2"
GEOJSON_DIR = "data/geojson/"

# ---- Config: geojsons, seeds, and targets ---- #

# Standard quarterly downloads
quarterly_geojsons = {
    "map.geojson": 40,
    "waterbodies_regions.geojson": 10,
}

seed_plan = {
    2022: {'Q1': 1234, 'Q2': 5678, 'Q3': 9101, 'Q4': 2022},
    2023: {'Q1': 42,   'Q2': 123,  'Q3': 7,    'Q4': 2023},
    2024: {'Q1': 88,   'Q2': 99,   'Q3': 100,  'Q4': 77},
}

quarters = {
    'Q1': ('01-01', '03-31'),
    'Q2': ('04-01', '06-30'),
    'Q3': ('07-01', '09-30'),
    'Q4': ('10-01', '12-31'),
}

# Flood events
flood_geojsons = {
    'germany21.geojson': {
        'quarter': 'germany21',
        'date_range': ('2021-07-14', '2021-08-05'),
        'seed': 2021,
        'count': 10
    },
    'germany24.geojson': {
        'quarter': 'germany24',
        'date_range': ('2024-05-30', '2024-06-08'),
        'seed': 2024,
        'count': 10
    },
    'boris24.geojson': {
        'quarter': 'boris24',
        'date_range': ('2024-09-09', '2024-09-30'),
        'seed': 202409,
        'count': 12
    }
}

# ---- Main Controller ---- #

def download_all_standard():
    for geojson_file, count in quarterly_geojsons.items():
        for year, seeds in seed_plan.items():
            for quarter, seed in seeds.items():
                print(f"\n📦 Downloading: {geojson_file} | {quarter} {year} | Seed: {seed}")
                random.seed(seed)

                from_date = f"{year}-{quarters[quarter][0]}"
                to_date = f"{year}-{quarters[quarter][1]}"

                geojson_path = os.path.join(GEOJSON_DIR, geojson_file)
                aoi_polygon = read_get_aoi_polygon(geojson_path)

                download_landsat_image_mask(
                    quarter=quarter,
                    num_images_per_q=count,
                    from_date=from_date,
                    to_date=to_date,
                    aoi=aoi_polygon,
                    config=get_config()
                )

def download_all_flood_events():
    for geojson_file, info in flood_geojsons.items():
        print(f"\n📦 Downloading flood event: {geojson_file} | {info['quarter']} | Seed: {info['seed']}")
        random.seed(info['seed'])

        geojson_path = os.path.join(GEOJSON_DIR, geojson_file)
        aoi_polygon = read_get_aoi_polygon(geojson_path)

        download_landsat_image_mask(
            quarter=info['quarter'],
            num_images_per_q=info['count'],
            from_date=info['date_range'][0],
            to_date=info['date_range'][1],
            aoi=aoi_polygon,
            config=get_config()
        )

def main():
    download_all_standard()
    download_all_flood_events()

if __name__ == "__main__":
    main()
