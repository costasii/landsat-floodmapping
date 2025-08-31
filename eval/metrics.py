import torch.nn.functional as F
import torch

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
