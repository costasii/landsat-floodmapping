import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader

from models.unet_simple import UNet
from data.dataset import LandsatTileDataset
from data.split import split_dataset_fixed_structure 
from eval.metrics import dice_score, iou_score
from eval.evaluate import evaluate_model_cm


# --- Training function ---

def train_weighted_unet_early_stopping(
    model, train_loader, val_loader, optimizer, num_epochs, device,
    class_weights=None, patience=5, checkpoint_dir="checkpoints", start_epoch=0
):
    criterion = nn.CrossEntropyLoss(weight=class_weights).to(device)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    os.makedirs(checkpoint_dir, exist_ok=True)

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    best_model_state = None
    best_water_dice = 0.0

    for epoch in range(start_epoch, num_epochs):
        model.train()
        train_loss = 0.0

        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Training"):
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_losses.append(train_loss / len(train_loader))

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        all_preds, all_masks = [], []

        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc="Validation"):
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                preds = outputs.argmax(dim=1)
                all_preds.append(preds)
                all_masks.append(masks)

        val_loss_avg = val_loss / len(val_loader)
        val_losses.append(val_loss_avg)

        # --- Metrics ---
        all_preds = torch.cat(all_preds)
        all_masks = torch.cat(all_masks)
        dice = dice_score(all_preds, all_masks)
        iou = iou_score(all_preds, all_masks)
        water_dice = dice[1]

        print(f"\n📉 Epoch {epoch+1} - Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_loss_avg:.4f}")
        print(f"🎯 Dice Coefficient: {dice}")
        print(f"📊 IoU Score: {iou}")

        # --- Save checkpoint ---
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch+1}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss_avg,
                'dice': dice,
                'iou': iou
            }, checkpoint_path)
            print(f"💾 Saved checkpoint at {checkpoint_path}")

        # --- Early stopping logic ---
        if water_dice > best_water_dice:
            best_water_dice = water_dice
            epochs_without_improvement = 0
            best_model_state = model.state_dict()
            print("✅ Water Dice improved. Saving best model.")
        else:
            epochs_without_improvement += 1
            print(f"⏸ No improvement in Water Dice for {epochs_without_improvement} epoch(s).")

        if epochs_without_improvement >= patience:
            print(f"⛔ Early stopping triggered after {epoch+1} epochs.")
            break

        scheduler.step()

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # --- Plot losses ---
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    return model

# --- Main script ---

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)

    # Weighted: Other = 1, Water = 10, Cloud = 1
    weights = torch.tensor([1.0, 10.0, 1.0], dtype=torch.float32).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

      # Load training/validation/test splits
    train_folders, val_folders, test_folders = split_dataset_fixed_structure("data/processed/LANDSAT_OT_L2")

    # Create dataloaders
    train_loader = DataLoader(LandsatTileDataset(train_folders), batch_size=4, shuffle=True)
    val_loader = DataLoader(LandsatTileDataset(val_folders), batch_size=4)
    test_loader = DataLoader(LandsatTileDataset(test_folders), batch_size=4)

    # Train model with early stopping
    trained_model = train_weighted_unet_early_stopping(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        num_epochs=50,
        device=device,
        class_weights=weights,
        patience=7,
        checkpoint_dir="checkpoints_unet_simple"
    )

    # Save best model
    torch.save(trained_model.state_dict(), "best_unet_simple_final.pth")
    print("✅ Final model saved to: best_unet_simple_final.pth")

    # Final evaluation on test set
    print("\n🚀 Evaluating on test set:")
    evaluate_model_cm(trained_model, test_loader, num_classes=3, device=device)

if __name__ == "__main__":
    main()
