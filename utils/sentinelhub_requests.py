from sentinelhub import SentinelHubRequest, MimeType, DataCollection, SHConfig
from utils.sentinelhub_config import get_config

def get_landsat(bbox, size, data_folder, time_interval=("2023-09-07", "2023-09-07"),
                data_collection=DataCollection.LANDSAT_OT_L2, config=get_config()):
    """
    Fetches and saves Landsat-8/9 data with all relevant bands.
    """
    evalscript_all_bands = """
        //VERSION=3
        function setup() {
          return {
            input: [{
              bands: ["B02", "B03", "B04", "B05", "B06", "B10", "dataMask"],
              units: ["REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "SURFACE_TEMPERATURE", "REFLECTANCE"]
            }],
            output: {
              bands: 7,
              sampleType: "AUTO"
            }
          };
        }

        function evaluatePixel(sample) {
          return [
            sample.B02, // Blue
            sample.B03, // Green
            sample.B04, // Red
            sample.B05, // NIR
            sample.B06, // SWIR 1
            sample.B10, // Thermal
            sample.dataMask
          ];
        }
    """

    request = SentinelHubRequest(
        data_folder=data_folder,
        evalscript=evalscript_all_bands,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=data_collection,
                time_interval=time_interval
            )
        ],
        responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=bbox,
        size=size,
        config=config
    )

    return request


def get_landsat_masks(bbox, size, data_folder, time_interval=("2023-09-07", "2023-09-07"),
                      data_collection=DataCollection.LANDSAT_OT_L2, config=get_config()):
    """
    Fetches masks classifying pixels as water, cloud, or other using NDSI/NDVI thresholds.
    """
    evalscript = """
        //VERSION=3
        function setup() {
          return {
            input: ["B02", "B03", "B04", "B05", "B06", "B07", "B10"],
            output: { bands: 3 }
          };
        }

        function evaluatePixel(sample) {
          let ndsi = (sample.B03 - sample.B06) / (sample.B03 + sample.B06);
          let ndvi = (sample.B05 - sample.B04) / (sample.B05 + sample.B04);

          let isBright = sample.B02 > 0.2 && sample.B03 > 0.2 && sample.B04 > 0.2;
          let isCold = sample.B10 < 300;
          let isLowNDVI = ndvi < 0.2;
          let isHighNDSI = ndsi > 0.3;

          let isCloud = (isBright && isCold && isLowNDVI);
          let isWater = isHighNDSI;

          if (isCloud) {
            return [1, 0, 0]; // Red for cloud
          } else if (isWater) {
            return [0, 0, 1]; // Blue for water
          } else {
            return [0, 0, 0]; // Black
          }
        }
    """

    request = SentinelHubRequest(
        data_folder=data_folder,
        evalscript=evalscript,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=data_collection,
                time_interval=time_interval
            )
        ],
        responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=bbox,
        size=size,
        config=config
    )

    return request
