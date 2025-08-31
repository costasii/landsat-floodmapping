import json
from shapely.geometry import shape
 
def read_get_aoi_polygon(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)
    return shape(data['features'][0]['geometry'])

