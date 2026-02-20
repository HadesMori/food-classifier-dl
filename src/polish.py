import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from model import FoodClassifier 
from dataloader import get_dataloaders
from tqdm import tqdm
from torchmetrics.classification import MulticlassF1Score
import os

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32  
NUM_EPOCHS = 12  
LR = 1e-5        
BEST_MODEL_PATH = "models/v7_best_model_107.pth"
SAVE_PATH = "models/food_classifier_v7_polished.pth"

def polish():
    print(f"Start Polishing from: {BEST_MODEL_PATH}")
    
    model = FoodClassifier(num_classes=107).to(DEVICE)
    
    if os.path.exists(BEST_MODEL_PATH):
        print("Loading weights...")
        checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print(f"Error: Model file {BEST_MODEL_PATH} not found!")
        return

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    
    metric_f1 = MulticlassF1Score(num_classes=107, average='macro').to(DEVICE)
    
    train_dl, val_dl, classes = get_dataloaders()
    best_f1 = 0.0

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        loop = tqdm(train_dl, desc=f"Polish Epoch {epoch+1}/{NUM_EPOCHS} train")
        
        for inputs, labels in loop:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            logits = model(inputs)
            loss = loss_fn(logits, labels)

            _, predicted = torch.max(logits, 1)
                
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
        train_acc = correct / total

        model.eval()
        correct = 0
        total = 0
        metric_f1.reset()
        
        loop = tqdm(val_dl, desc=f"Polish Epoch {epoch+1}/{NUM_EPOCHS} val")
        with torch.inference_mode():
            for inputs, labels in loop:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                logits = model(inputs)
                _, predicted = torch.max(logits, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                metric_f1.update(predicted, labels)

        val_acc = correct / total
        f1 = metric_f1.compute().item()
        
        print(f"Epoch {epoch+1}: Train Acc: {train_acc*100:.2f}%")
        print(f"Epoch {epoch+1}: Val Acc: {val_acc*100:.2f}% | F1: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"POLISHED BEST SAVED! F1: {best_f1*100:.2f}%")

if __name__ == "__main__":
    polish()