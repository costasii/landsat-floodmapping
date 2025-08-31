from sentinelhub import WebFeatureService, BBox, CRS, DataCollection
from datetime import datetime
from utils.sentinelhub_config import get_config
import random
from shapely.geometry import Polygon, Point, box


def check_tiles_overlap_landsat(bbox,date_from,date_to,data_collection=DataCollection.LANDSAT_OT_L2,cloud_coverage_max=0.5,config=config_mirta):
  wfs = WebFeatureService(
    bbox=bbox,
    time_interval=(date_from,date_to),
    data_collection=data_collection,
    config=get_config(),
    maxcc=cloud_coverage_max,  # Max Cloud Cover %
    )

  formatted_list = [dt.strftime('%Y-%m-%d') for dt in wfs.get_dates()]

  unique_dates = []
  for date in formatted_list:
    if formatted_list.count(date) == 1:
      unique_dates.append(date)
  return unique_dates

def tile_at_min_cc_landsat(bbox,date_from,date_to,data_collection=DataCollection.LANDSAT_OT_L2,cloud_coverage_max=0.5, config=get_config()):
    tile_dates = check_tiles_overlap_landsat(bbox,date_from,date_to,data_collection,cloud_coverage_max-0.5)

    while len(tile_dates)>0 and cloud_coverage_max >= 0:
        cloud_coverage_max = cloud_coverage_max - 0.05
        tile_dates = check_tiles_overlap_landsat(bbox,date_from,date_to,data_collection,cloud_coverage_max)

    return check_tiles_overlap_landsat(bbox,date_from,date_to,data_collection,cloud_coverage_max+0.05, config=get_config())


def generate_random_point_in_polygon(polygon):
  min_x, min_y, max_x, max_y = polygon.bounds
  while True:
    random_point = Point(random.uniform(min_x, max_x), random.uniform(min_y, max_y))
    if polygon.contains(random_point):
      return random_point

def generate_random_bbox(polygon, bbox_size=0.01):
  random_point = generate_random_point_in_polygon(polygon)
  small_bbox=  BBox(bbox=( random_point.x - bbox_size / 2,
                          random_point.y - bbox_size / 2,
                           random_point.x + bbox_size / 2,
                           random_point.y + bbox_size / 2),
                     crs=CRS.WGS84)

  return small_bbox
