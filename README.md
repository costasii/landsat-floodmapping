# Flood Mapping Pipeline with U-Net and Monte Carlo Dropout with Landsat data
This project aims to develop a machine learning-based approach for interpreting satellite imagery to assess flood extent with probabilistic metric.

## 🔁 How This Repo Was Used

This project was originally developed in Google Colab and JupyterHub:

- **Colab / Google Drive** was used to download Landsat data and JRC Water Occurrence patches.
-  **JupyterHub** was used to unzip, preprocess, and train the segmentation models.

All code has now been restructured to work **locally**, so users only need:

1. A SentinelHub account.
2. Local Python environment (Anaconda/venv).
3. Running:
   ```bash
   python preprocessing/download_dataset.py

to get the same dataset. Be aware that you need more than 2GB of memory for the download. You can adjust the numbers of images downloaded if you want a smaller dataset.

## 🔧 0. Environment Setup

Clone the repository:

```bash
git clone https://github.com/your-user/flood-mapping-unet.git
cd flood-mapping-unet
```

Create and activate a conda environment:

```bash
conda env create -f environment.yml
conda activate flood-mapping
```

Set up SentinelHub credentials:

Create a .env file at the root with:
```bash
CLIENT_ID=your-client-id
CLIENT_SECRET=your-client-secret
INSTANCE_ID=your-instance-id
```

## 📥 1. Download Landsat Images & Masks
```bash
python scripts/download_main.py
```
This script:

- Downloads Landsat images for multiple regions and quarters using geojsons and fixed seeds;

A- utomatically filters based on cloud cover and nodata;

- Stores RGB+NIR bands and generated cloud/water masks.

## 🧼 2. Preprocessing
### 2.1 Manual Mask Correction
Manually inspect masks for snow/ice misclassification (e.g. in alpine regions) and correct them using NDWI and NDSI indices. Clouds are often confused with snow in high-altitude images. This step ensures cleaner training data, especially for regions above 1000m.

1. **Launch the script**:
```bash
python scripts/manual_mask_correction.py
```
2. **You will be shown one image at a time**, focusing on areas above 1000m elevation. For each image:
- Press `Enter` to skip
- Type `c` to correct the mask

3. **Correction logic (when you type `c`)**:
- If the white area is actually **ice/snow** (not cloud), the cloud pixels will be removed.
- Correction is based on:
  - `NDSI > 0.4` → pixel is ice → label changed to **Other**
  - `NDWI > 0.3 and NDSI < 0.4` → pixel is water → label changed to **Water**

### 2.2 JRC Water Occurrence Correction
This step improves the masks by adding missing water pixels using the [JRC Global Surface Water](https://global-surface-water.appspot.com/) dataset from Earth Engine.

```bash
python scripts/jrc_mask_correction.py
```
This will:

- Export JRC water patches using Earth Engine for every Landsat mask

- Resample and overlay each patch on its corresponding mask

- Add water pixels where the JRC dataset shows permanent water

- Each corrected mask is saved as: corrected_response.tiff

### 2.3 Adjust bands
Trim Landsat TIFFs to keep only 4 bands: Red, Green, Blue, NIR

```bash
python scripts/adjust_bands.py
```

### 2.4 Upsample Landsat to Sentinel Resolution (10m)

Since we will test our model to Sentinel-2 data, we should match our Landsat resolution to it:
1. **Cropped** to center 228×228 pixels (≈ 6.8×6.8 km)
2. **Resampled** to 10m resolution using GDAL (`bilinear` for images, `nearest` for masks)

Run:
```bash
python scripts/resample.py
```
Output is saved as:
.../resampled_response.tiff

## 3. Model Training & Evaluation

### 3.1 Baseline: U-Net Simple

Train the weighted baseline U-Net model on the preprocessed Landsat dataset:
```bash
python train/train_unet_simple.py
```
This script:

- Trains with class weights (Water = 10)

- Performs early stopping based on Water Dice

- Automatically evaluates on Landsat test set

- Saves model to: best_unet_simple_final.pth

### 3.2 Monte Carlo Dropout U-Net
```bash
python train/train_unet_mc.py
```

```bash
# 1. Evaluate on Landsat test set
python eval/eval_visualize_mc.py

# 2. Evaluate on Sentinel test data (from data/test-sentinel)
python eval/eval_visualize_mc.py --test-sentinel

# 3. Add visualization
python eval/eval_visualize_mc.py --test-sentinel --visualize --vis-index 0

# 4. See evaluation of the image before the flood and after the flood
python eval/eval_visualize_mc.py --flood_eval

```
Visual output:

- NDWI map

- Ground truth mask

- Predicted probability map for water