import torch
import torch.nn as nn
from tqdm import tqdm
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import random

from model import FoodClassifier
from dataloader import get_dataloaders

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
MODEL_PATH = "models/food_classifier_v7_polished.pth"

def calculate_topk_accuracy(output, target, topk=(1, 5)):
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

def plot_top_confusions(y_true, y_pred, class_names, top_n=10, save_path="top_confusions.png"):
    cm = confusion_matrix(y_true, y_pred)
    np.fill_diagonal(cm, 0)
    
    error_sums = cm.sum(axis=1) + cm.sum(axis=0)
    top_error_indices = np.argsort(error_sums)[-top_n:]
    
    cm_truncated = confusion_matrix(y_true, y_pred)
    cm_truncated = cm_truncated[top_error_indices][:, top_error_indices]
    
    top_class_names = [class_names[i].replace('_', ' ').capitalize() for i in top_error_indices]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_truncated, annot=True, fmt='d', cmap='Blues',
                xticklabels=top_class_names, yticklabels=top_class_names)
    
    plt.title(f'Top-{top_n} Most Confused Classes')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Confusion matrix saved to {save_path}")

def print_class_report(y_true, y_pred, class_names):
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    
    # Filter out average metrics
    class_metrics = {k: v for k, v in report.items() if k in class_names}
    
    # Sort by F1-score
    sorted_classes = sorted(class_metrics.items(), key=lambda item: item[1]['f1-score'], reverse=True)
    
    best_5 = sorted_classes[:5]
    worst_5 = sorted_classes[-5:]
    
    print("\n" + "="*40)
    print("TOP-5 BEST PERFORMING CLASSES")
    print("="*40)
    for name, metrics in best_5:
        print(f"{name.capitalize()}: F1-Score: {metrics['f1-score']:.2f} | Precision: {metrics['precision']:.2f} | Recall: {metrics['recall']:.2f}")

    print("\n" + "="*40)
    print("TOP-5 WORST PERFORMING CLASSES")
    print("="*40)
    for name, metrics in worst_5:
        print(f"{name.capitalize()}: F1-Score: {metrics['f1-score']:.2f} | Precision: {metrics['precision']:.2f} | Recall: {metrics['recall']:.2f}")

def denormalize_image(tensor):
    # Standard ImageNet denormalization
    image = tensor.cpu().numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = std * image + mean
    image = np.clip(image, 0, 1)
    return image

def plot_edge_cases(model, val_loader, device, class_names, save_path="edge_cases.png"):
    model.eval()
    correct_samples = []
    incorrect_samples = []
    
    print("Collecting edge cases for visualization...")
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            for i in range(inputs.size(0)):
                is_correct = preds[i] == labels[i]
                sample = {
                    'image': inputs[i],
                    'true': class_names[labels[i]],
                    'pred': class_names[preds[i]]
                }
                
                if is_correct and len(correct_samples) < 20:
                    correct_samples.append(sample)
                elif not is_correct and len(incorrect_samples) < 20:
                    incorrect_samples.append(sample)
                    
            if len(correct_samples) >= 4 and len(incorrect_samples) >= 4:
                break
                
    # Select 4 random correct and 4 random incorrect
    sel_correct = random.sample(correct_samples, 4)
    sel_incorrect = random.sample(incorrect_samples, 4)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Expectations vs Reality (Edge Cases)', fontsize=20, y=1.05)
    
    # Plot correct matches (Row 1)
    for idx, sample in enumerate(sel_correct):
        ax = axes[0, idx]
        img = denormalize_image(sample['image'])
        ax.imshow(img)
        ax.axis('off')
        title = f"True: {sample['true'].capitalize()}\nPred: {sample['pred'].capitalize()}"
        ax.set_title(title, color='green', fontsize=12, fontweight='bold')
        
    # Plot incorrect matches (Row 2)
    for idx, sample in enumerate(sel_incorrect):
        ax = axes[1, idx]
        img = denormalize_image(sample['image'])
        ax.imshow(img)
        ax.axis('off')
        title = f"True: {sample['true'].capitalize()}\nPred: {sample['pred'].capitalize()}"
        ax.set_title(title, color='red', fontsize=12, fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Edge cases visual saved to {save_path}")

def evaluate():
    print(f"Evaluating model: {MODEL_PATH}")
    
    _, val_loader, _ = get_dataloaders()
    
    # Extract class names dynamically from the dataset
    if hasattr(val_loader.dataset, 'classes'):
        class_names = val_loader.dataset.classes
    elif hasattr(val_loader.dataset, 'dataset') and hasattr(val_loader.dataset.dataset, 'classes'):
        class_names = val_loader.dataset.dataset.classes
    else:
        print("Warning: Could not find class names in dataset. Using default labels.")
        class_names = [f"Class_{i}" for i in range(107)]
        
    num_classes = len(class_names)
    
    model = FoodClassifier(num_classes=num_classes).to(DEVICE)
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
    
    top1_avg = 0.0
    top5_avg = 0.0
    total_batches = len(val_loader)
    
    all_preds = []
    all_labels = []

    with torch.no_grad():
        loop = tqdm(val_loader, desc="Calculating Metrics")
        for inputs, labels in loop:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            outputs = model(inputs)

            acc1, acc5 = calculate_topk_accuracy(outputs, labels, topk=(1, 5))
            
            top1_avg += acc1.item()
            top5_avg += acc5.item()
            
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            loop.set_postfix(top1=f"{acc1.item():.1f}%", top5=f"{acc5.item():.1f}%")

    print("\n" + "="*40)
    print(f"FINAL RESULTS")
    print("="*40)
    print(f"Top-1 Accuracy: {top1_avg / total_batches:.2f}%")
    print(f"Top-5 Accuracy: {top5_avg / total_batches:.2f}%")
    print("="*40)
    
    # 1. Confusion Matrix
    plot_top_confusions(np.array(all_labels), np.array(all_preds), class_names, top_n=10)
    
    # 2. Classification Report (Best/Worst)
    print_class_report(np.array(all_labels), np.array(all_preds), class_names)
    
    # 3. Edge Cases Visual
    plot_edge_cases(model, val_loader, DEVICE, class_names)

if __name__ == "__main__":
    evaluate()