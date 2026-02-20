import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from model import FoodClassifier
from tqdm import tqdm
import os
from dataloader import get_dataloaders

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
MODEL_PATH = "models/food_classifier_v7_polished.pth"

def calculate_topk_accuracy(output, target, topk=(1, 5)):
    """
    Calculates accuracy for list of k (top-1, top-5)
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def evaluate():
    print(f"Evaluating model: {MODEL_PATH}")
    
    model = FoodClassifier(num_classes=107).to(DEVICE)
    if os.path.exists(MODEL_PATH):
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("Weights loaded.")
    else:
        print(f"Error: File {MODEL_PATH} not found.")
        return

    model.eval()
    _, val_loader, _ = get_dataloaders()
    
    top1_avg = 0.0
    top5_avg = 0.0
    total_batches = len(val_loader)

    with torch.no_grad():
        loop = tqdm(val_loader, desc="Calculating Metrics")
        for inputs, labels in loop:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            outputs = model(inputs)

            acc1, acc5 = calculate_topk_accuracy(outputs, labels, topk=(1, 5))
            
            top1_avg += acc1.item()
            top5_avg += acc5.item()
            
            loop.set_postfix(top1=f"{acc1.item():.1f}%", top5=f"{acc5.item():.1f}%")

    print("\n" + "="*40)
    print(f"FINAL RESULTS")
    print("="*40)
    print(f"Top-1 Accuracy: {top1_avg / total_batches:.2f}%")
    print(f"Top-5 Accuracy: {top5_avg / total_batches:.2f}%")
    print("="*40)

if __name__ == "__main__":
    evaluate()