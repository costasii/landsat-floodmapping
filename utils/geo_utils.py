import numpy as np
import requests
import rasterio

def get_max_elevation(lat, lon, delta=0.01):
    url = f"https://api.opentopodata.org/v1/aster30m?locations={lat+delta},{lon+delta}|{lat-delta},{lon-delta}"
    try:
        resp = requests.get(url)
        data = resp.json()
        elevations = [res["elevation"] for res in data["results"] if res["elevation"] is not None]
        return max(elevations) if elevations else "Unknown"
    except:
        return "Unknown"
def get_coords_from_tiff(tiff_path):
    with rasterio.open(tiff_path) as src:
        bounds = src.bounds
        center_lon = (bounds.left + bounds.right) / 2
        center_lat = (bounds.top + bounds.bottom) / 2
    return center_lat, center_lon
