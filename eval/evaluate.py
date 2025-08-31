from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np
import torch
import tqdm

def evaluate_model_cm(model, dataloader, num_classes=3, device="cuda"):
    model.eval()
    model.to(device)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="🧪 Evaluating"):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)  # (B, C, H, W)
            preds = torch.argmax(outputs, dim=1)  # (B, H, W)

            all_preds.extend(preds.cpu().numpy().reshape(-1))
            all_labels.extend(masks.cpu().numpy().reshape(-1))

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Classification report (3 classes)
    print("\n📋 Classification Report (3 classes):")
    print(classification_report(
        all_labels,
        all_preds,
        labels=list(range(num_classes)),
        target_names=["Other", "Water", "Cloud"],
        zero_division=0
    ))

    
    # 1 → Water, 0 → Not-Water (Other + Cloud)
    binary_preds = (all_preds == 1).astype(int)
    binary_labels = (all_labels == 1).astype(int)
    
    # Compute confusion matrix: rows = true, columns = predicted
    # [[TN, FP],
    #  [FN, TP]]
    cm = confusion_matrix(binary_labels, binary_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\n🔎 Water Class Error Analysis:")
    print(f"❌ False Positives (predicted water, but it's not): {fp}")
    print(f"❌ False Negatives (missed water): {fn}")
