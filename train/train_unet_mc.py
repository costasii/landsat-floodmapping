import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from models.unet_mc import UNet_MC
from data.dataset import LandsatTileDataset
from data.split import split_dataset_fixed_structure
from eval.metrics import dice_score, iou_score
from train.utils_mc import train_weighted_unet_mc_dropout

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet_MC().to(device)

    weights = torch.tensor([1.0, 5.0, 1.0], dtype=torch.float32).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    train_folders, val_folders, _ = split_dataset_fixed_structure("data/processed/LANDSAT_OT_L2")
    train_loader = DataLoader(LandsatTileDataset(train_folders), batch_size=4, shuffle=True)
    val_loader = DataLoader(LandsatTileDataset(val_folders), batch_size=4)

    trained_model = train_weighted_unet_mc_dropout(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        num_epochs=50,
        device=device,
        class_weights=weights,
        patience=7,
        checkpoint_dir="checkpoints_unet_mc"
    )

    torch.save(trained_model.state_dict(), "best_unet_mc_final.pth")
    print("✅ Final model saved to: best_unet_mc_final.pth")

if __name__ == "__main__":
    main()
