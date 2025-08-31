# training/utils_mc.py
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
import os

def dice_score(pred, target, epsilon=1e-6):
    pred = F.one_hot(pred, num_classes=3).permute(0, 3, 1, 2)
    target = F.one_hot(target, num_classes=3).permute(0, 3, 1, 2)
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2 * intersection + epsilon) / (union + epsilon)
    return dice.mean(dim=0).cpu().numpy()

def iou_score(pred, target, epsilon=1e-6):
    pred = F.one_hot(pred, num_classes=3).permute(0, 3, 1, 2)
    target = F.one_hot(target, num_classes=3).permute(0, 3, 1, 2)
    intersection = (pred & target).sum(dim=(2, 3)).float()
    union = (pred | target).sum(dim=(2, 3)).float()
    iou = (intersection + epsilon) / (union + epsilon)
    return iou.mean(dim=0).cpu().numpy()

def enable_dropout(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout) or isinstance(m, torch.nn.Dropout2d):
            m.train()

def mc_dropout_validation(model, images, num_samples=20, device="cuda"):
    model.eval()
    enable_dropout(model)
    probs = []

    with torch.no_grad():
        for _ in range(num_samples):
            outputs = model(images)
            softmax = F.softmax(outputs, dim=1)
            probs.append(softmax.unsqueeze(0))

    probs = torch.cat(probs, dim=0).mean(dim=0)
    return probs

def train_weighted_unet_mc_dropout(
    model, train_loader, val_loader, optimizer, num_epochs, device,
    class_weights=None, patience=7, checkpoint_dir="checkpoints", start_epoch=0,
    mc_samples=20
):
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights).to(device)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    best_water_dice = 0.0
    epochs_without_improvement = 0
    best_model_state = None

    os.makedirs(checkpoint_dir, exist_ok=True)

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

        model.eval()
        val_loss = 0.0
        all_preds = []
        all_masks = []

        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc="Validation"):
                images, masks = images.to(device), masks.to(device)
                probs = mc_dropout_validation(model, images, num_samples=mc_samples, device=device)
                log_probs = torch.log(probs + 1e-8)
                loss = F.nll_loss(log_probs, masks, weight=class_weights)
                val_loss += loss.item()

                preds = probs.argmax(dim=1)
                all_preds.append(preds)
                all_masks.append(masks)

        val_loss_avg = val_loss / len(val_loader)
        val_losses.append(val_loss_avg)

        all_preds = torch.cat(all_preds)
        all_masks = torch.cat(all_masks)
        dice = dice_score(all_preds, all_masks)
        iou = iou_score(all_preds, all_masks)
        water_dice = dice[1]

        print(f"\n📉 Epoch {epoch+1} - Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_loss_avg:.4f}")
        print(f"🎯 Dice Coefficient: {dice}")
        print(f"📊 IoU Score: {iou}")

        full_checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss_avg,
            'dice': dice,
            'iou': iou,
            'best_water_dice': best_water_dice,
            'train_losses': train_losses,
            'val_losses': val_losses
        }
        latest_ckpt_path = os.path.join(checkpoint_dir, "latest_checkpoint.pth")
        torch.save(full_checkpoint, latest_ckpt_path)

        if (epoch + 1) % 5 == 0:
            periodic_ckpt = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch+1}.pth")
            torch.save(full_checkpoint, periodic_ckpt)
            print(f"💾 Saved backup checkpoint at {periodic_ckpt}")

        if water_dice > best_water_dice:
            best_water_dice = water_dice
            epochs_without_improvement = 0
            best_model_state = model.state_dict()
            best_ckpt_path = os.path.join(checkpoint_dir, "best_checkpoint.pth")
            torch.save(full_checkpoint, best_ckpt_path)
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

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss (MC Dropout)")
    plt.legend()
    plt.grid(True)
    plt.show()

    return model
