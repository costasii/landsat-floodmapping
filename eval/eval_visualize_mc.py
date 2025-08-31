import os
import re
import torch
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from models.unet_mc import UNet_MC
from data.dataset import LandsatTileDataset
from data.split import split_dataset_fixed_structure
from train.utils_mc import enable_dropout
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate U-Net MC model")
    parser.add_argument("--test-sentinel", action="store_true", help="Use Sentinel test data from data/test-sentinel")
    parser.add_argument("--visualize", action="store_true", help="Visualize one prediction")
    parser.add_argument("--vis-index", type=int, default=0, help="Index of folder to visualize")
    parser.add_argument("--flood-eval", action="store_true", help="Run flood event comparison visualization")
  
    return parser.parse_args()


def mc_dropout_water_prob(tile_tensor, model, samples=20):
        model.eval()
        enable_dropout(model)
        preds = []

        with torch.no_grad():
            for _ in range(samples):
                output = model(tile_tensor)  # (1, C, H, W)
                probs = F.softmax(output, dim=1)[:, 1]  # Water class only, shape: (1, H, W)
                preds.append(probs.cpu())

        stacked = torch.stack(preds, dim=0)  # (samples, 1, H, W)
        return stacked.mean(dim=0).squeeze(0).numpy()  # (H, W)

def evaluate_model_with_probs(model, dataloader, threshold=0.5, device="cuda", mc_samples=20):
    model.to(device)
    model.eval()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="🧪 Evaluating with MC Dropout"):
            images = images.to(device)
            masks = masks.to(device)

            probs = mc_dropout_water_prob(model, images, num_samples=mc_samples, device=device)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(masks.cpu().numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    prob_flat = all_probs.reshape(-1)
    label_flat = all_labels.reshape(-1)

    label_bin = (label_flat == 1).astype(int)
    pred_bin = (prob_flat >= threshold).astype(int)

    print("\n📋 Classification Report (Binary Water Detection):")
    print(classification_report(
        label_bin,
        pred_bin,
        target_names=["Other+Cloud", "Water"],
        zero_division=0
    ))

    cm = confusion_matrix(label_bin, pred_bin)
    tn, fp, fn, tp = cm.ravel()
    print(f"\n🔎 Water Class Error Analysis:")
    print(f"❌ False Positives (predicted water, but it's not): {fp}")
    print(f"❌ False Negatives (missed water): {fn}")

    return all_probs, all_labels


def visualize_floodmap_test(test_folders, index, model, device="cuda", mc_samples=20):

    folder_path = test_folders[index]
    print(f"📂 Using folder: {folder_path}")

    model.eval()
    model.to(device)

    image_tiles = {}
    mask_tiles = {}
    pattern = re.compile(r"_(\d{2})_(\d{2})_L\.tif$")

    for file in os.listdir(folder_path):
        match = pattern.search(file)
        if not match:
            continue
        row, col = int(match.group(1)), int(match.group(2))
        full_path = os.path.join(folder_path, file)

        with rasterio.open(full_path) as src:
            data = src.read()

            if file.startswith("rgb_nir_"):
                image_tiles[(row, col)] = data
            elif file.startswith("mask_"):
                mask_tiles[(row, col)] = data

    if not image_tiles or not mask_tiles:
        print("❌ No image or mask tiles found.")
        return

    tile_height, tile_width = next(iter(image_tiles.values())).shape[1:]
    max_row = max(k[0] for k in image_tiles) + 1
    max_col = max(k[1] for k in image_tiles) + 1

    full_image = np.zeros((4, max_row * tile_height, max_col * tile_width), dtype=np.float32)
    full_mask = np.zeros((max_row * tile_height, max_col * tile_width), dtype=np.uint8)
    full_prob = np.zeros((max_row * tile_height, max_col * tile_width), dtype=np.float32)

    for (row, col), tile in tqdm(image_tiles.items(), desc="🔍 Predicting probabilities"):
        y, x = row * tile_height, col * tile_width
        norm_tile = tile.astype(np.float32) / 10000.0
        full_image[:, y:y+tile_height, x:x+tile_width] = norm_tile

        input_tensor = torch.from_numpy(norm_tile).unsqueeze(0).to(device)  # (1, 4, H, W)
        prob_map = mc_dropout_water_prob(input_tensor, model, samples=mc_samples)
        full_prob[y:y+tile_height, x:x+tile_width] = prob_map

    for (row, col), tile in mask_tiles.items():
        y, x = row * tile_height, col * tile_width
        full_mask[y:y+tile_height, x:x+tile_width] = tile[0]

    green = full_image[1]
    nir = full_image[3]
    
    ndwi = (green - nir) / (green + nir + 1e-6)
    ndwi = np.clip(ndwi, -1, 1)  # NDWI values are typically in [-1, 1]
    
    # Normalize to [0, 1] for display
    ndwi_vis = (ndwi + 1) / 2


    # Class distribution
    unique, counts = np.unique(full_mask, return_counts=True)
    class_labels = {0: "Other", 1: "Water", 2: "Cloud"}
    print("\n📊 Pixel count per class in ground truth mask:")
    for val, count in zip(unique, counts):
        label = class_labels.get(val, f"Class {val}")
        print(f"  {label}: {count} pixels")

    # Plot
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))

    axs[0].imshow(ndwi_vis, cmap='BrBG')  # or 'cividis', 'viridis', 'gray'
    axs[0].set_title("NDWI (Water Index)")
    axs[0].axis('off')
    im0 = axs[0].imshow(ndwi_vis, cmap='BrBG')
    plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)


    cmap = plt.cm.get_cmap('tab10', 3)
    axs[1].imshow(full_mask, cmap=cmap, vmin=0, vmax=2)
    axs[1].set_title("Ground Truth Mask")
    axs[1].axis('off')

    im = axs[2].imshow(full_prob, cmap='Blues', vmin=0, vmax=1)
    axs[2].set_title("Water Probability Map")
    axs[2].axis('off')
    plt.colorbar(im, ax=axs[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()

from utils.index_utils import compute_ndwi
def mc_dropout_water_prob_single(model, tile_tensor, samples=20, device="cuda"):
    model.eval()
    enable_dropout(model)
    preds = []

    with torch.no_grad():
        for _ in range(samples):
            output = model(tile_tensor)
            probs = F.softmax(output, dim=1)[:, 1]  # Water class
            preds.append(probs.cpu())

    stacked = torch.stack(preds, dim=0)
    return stacked.mean(dim=0).squeeze(0).numpy()


def load_tiles(folder):
    """Returns a dict: {tile_id: (img_path, mask_path)}"""
    tiles = {}
    for f in os.listdir(folder):
        if f.startswith("rgb_nir_") and f.endswith(".tif"):
            tile_id = f.replace("rgb_nir_", "").replace(".tif", "")
            img_path = os.path.join(folder, f)
            mask_path = os.path.join(folder, f"mask_{tile_id}.tif")
            if os.path.exists(mask_path):
                tiles[tile_id] = (img_path, mask_path)
    return tiles



def eval_flood_comparison(model, data_dir="data/test-flood", threshold=0.7, device="cuda", samples=20):
    model.to(device)
    model.eval()

    before_dir = os.path.join(data_dir, "before")
    flood_dir = os.path.join(data_dir, "flood")

    before_tiles = load_tiles(before_dir)
    flood_tiles = load_tiles(flood_dir)

    pred_total, flood_total = 0, 0

    # Example for visualization
    example_ndwi_before = None
    example_ndwi_after = None
    example_prob = None
    example_diff = None

    for tile_id, (img_path, mask_path) in before_tiles.items():
        if tile_id not in flood_tiles:
            print(f"⚠️ Skipping {tile_id}: No matching flood mask found.")
            continue

        # Load before image
        with rasterio.open(img_path) as src:
            before_img = src.read().astype(np.float32)
            norm_img = before_img / 255.0 if before_img.max() <= 255 else before_img / 10000.0
            input_tensor = torch.from_numpy(norm_img).unsqueeze(0).to(device)
            ndwi_before = compute_ndwi(norm_img)

        # Predict water
        probs = mc_dropout_water_prob_single(model, input_tensor, samples=samples, device=device)
        pred_mask = (probs >= threshold).astype(np.uint8)
        pred_total += np.sum(pred_mask)

        # Load flood image and flood mask
        flood_img_path, flood_mask_path = flood_tiles[tile_id]

        with rasterio.open(flood_img_path) as src:
            flood_img = src.read().astype(np.float32)
            flood_img = flood_img / 255.0 if flood_img.max() <= 255 else flood_img / 10000.0
            ndwi_after = compute_ndwi(flood_img)

        with rasterio.open(flood_mask_path) as src:
            flood_mask = src.read(1)
            flood_water = (flood_mask == 1).astype(np.uint8)
            flood_total += np.sum(flood_water)

        # Difference map
        diff_map = flood_water - pred_mask  # 1 = missed, -1 = false positive

        if example_ndwi_before is None:
            example_ndwi_before = ndwi_before
            example_ndwi_after = ndwi_after
            example_prob = probs
            example_diff = diff_map

    diff = flood_total - pred_total
    percent_diff = (diff / pred_total * 100) if pred_total > 0 else float('inf')

    print(f"\n🌊 Flood Evaluation")
    print(f"🟦 Predicted total water pixels (before flood): {pred_total}")
    print(f"🟩 Total water pixels in flood mask:            {flood_total}")
    print(f"📈 Increase in water pixels:                   {diff} ({percent_diff:.2f}%)")

    # Visualization
    if example_prob is not None:
        fig, axs = plt.subplots(1, 4, figsize=(22, 6))

        im0 = axs[0].imshow(example_ndwi_before, cmap="BrBG", vmin=0, vmax=1)
        axs[0].set_title("NDWI Before Flood")
        axs[0].axis("off")
        plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)

        im1 = axs[1].imshow(example_ndwi_after, cmap="BrBG", vmin=0, vmax=1)
        axs[1].set_title("NDWI After Flood")
        axs[1].axis("off")
        plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

        im2 = axs[2].imshow(example_prob, cmap="Blues", vmin=0, vmax=1)
        axs[2].set_title("Predicted Water Probability")
        axs[2].axis("off")
        plt.colorbar(im2, ax=axs[2])

        im3 = axs[3].imshow(example_diff, cmap="bwr", vmin=-1, vmax=1)
        axs[3].set_title("Prediction vs Flood Difference\n(1=Missed, -1=False)")
        axs[3].axis("off")
        plt.colorbar(im3, ax=axs[3])

        plt.tight_layout()
        plt.show()
    else:
        print("❌ No valid tile to visualize.")



def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet_MC().to(device)
    model.load_state_dict(torch.load("best_unet_mc_final.pth", map_location=device))

    if args.test_sentinel:
        print("🚀 Evaluating on Sentinel test data")
        sentinel_path = "data/test-sentinel"
        test_folders = [os.path.join(sentinel_path, d) for d in os.listdir(sentinel_path) if os.path.isdir(os.path.join(sentinel_path, d))]
    else:
        print("🚀 Evaluating on Landsat test split")
        _, _, test_folders = split_dataset_fixed_structure("data/processed/LANDSAT_OT_L2")

    test_loader = DataLoader(LandsatTileDataset(test_folders), batch_size=4)

    all_probs, all_labels = evaluate_model_with_probs(
        model=model,
        dataloader=test_loader,
        threshold=0.7,
        device=device,
        mc_samples=20
    )

    if args.visualize:
        print("\n🔍 Visualizing prediction for folder index:", args.vis_index)
        visualize_floodmap_test(test_folders, index=args.vis_index, model=model, device=device)
    
    if args.flood_eval:
        print("\n🌊 Running flood event evaluation...")
        eval_flood_comparison(model=model, data_dir="data/test-flood", device=device)

if __name__ == "__main__":
    main()
