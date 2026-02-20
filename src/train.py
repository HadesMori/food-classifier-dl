import torch
from torch import nn
from torch.utils.data import DataLoader
from model import FoodClassifier
from dataloader import get_dataloaders
from tqdm import tqdm
from PIL import ImageFile
import warnings
from config import SAVE_MODEL_DIR
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassPrecision, MulticlassRecall, MulticlassF1Score
import numpy as np
import pandas as pd

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore", message="Truncated File Read")

def rand_bbox(size, lam):
    """Генерує випадковий прямокутник для вирізання"""
    W = size[2]
    H = size[3]
    
    # Вираховуємо розмір квадрата на основі lambda
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # Вибираємо випадковий центр
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    # Обмежуємо координати, щоб не вилізти за межі
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def cutmix_data(x, y, alpha=1.0, device='cuda'):
    """Вирізає шматок з однієї картинки і вставляє в іншу"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    # Генеруємо координати квадрата
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    
    # Вставляємо вирізаний шматок з випадкової картинки (x[index]) в поточну (x)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    
    # Коригуємо lambda, щоб вона відповідала реальній площі вирізаного шматка
    # (через округлення пікселів вона може трохи відрізнятися від початкової)
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(-1) * x.size(-2)))
    
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam

def mixup_data(x, y, alpha=1.0, device='cuda'):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def accuracy(outputs: torch.Tensor, targets: torch.Tensor):
    _, predicted = torch.max(outputs, 1)

    correct = (predicted == targets).sum().item()

    total = targets.size(0)

    accuracy = correct / total

    return accuracy


def train(model: nn.Module, num_epochs, loss_fn: nn.CrossEntropyLoss, optimizer: torch.optim.Optimizer, train_dl: DataLoader, val_dl, device, scheduler, num_classes):
    SAVE_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    metrics = MetricCollection({
        'acc': MulticlassAccuracy(num_classes=107),
        'precision': MulticlassPrecision(num_classes=107, average='macro'),
        'recall': MulticlassRecall(num_classes=107, average='macro'),
        'f1': MulticlassF1Score(num_classes=107, average='macro')
    }).to(device)

    history = []
    best_f1 = 0.0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_acc_metric = MulticlassAccuracy(num_classes=107).to(device)

        train_loop = tqdm(train_dl, desc=f"Epoch {epoch+1}/{num_epochs} train")
        for batch_index, (inputs, labels) in enumerate(train_loop):
            inputs = inputs.to(device)
            labels = labels.to(device)

            r = np.random.rand(1)

            if r < 0.5:
                inputs, labels_a, labels_b, lam = mixup_data(inputs, labels, alpha=0.4, device=device)
            else:
                inputs, labels_a, labels_b, lam = cutmix_data(inputs, labels, alpha=1.0, device=device)

            logits = model(inputs)
            loss = mixup_criterion(loss_fn, logits, labels_a, labels_b, lam)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
            train_loss += loss.item() * inputs.size(0)
            train_acc_metric.update(logits, labels)

            batch_acc = accuracy(logits, labels)
            
            train_loop.set_postfix(loss=f"{loss.item():.4f}", acc=f"{batch_acc*100:.1f}%")
        
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        epoch_train_loss = train_loss / len(train_dl.dataset)
        epoch_train_acc = train_acc_metric.compute().item()
        train_acc_metric.reset()

        model.eval()
        val_loss = 0.0

        with torch.inference_mode():
            val_loop = tqdm(val_dl, desc=f"Epoch {epoch+1}/{num_epochs} val")
            for batch_index, (inputs, labels) in enumerate(val_loop):
                inputs = inputs.to(device)
                labels = labels.to(device)

                logits = model(inputs)
                loss = loss_fn(logits, labels)

                val_loss += loss.item() * inputs.size(0)
                batch_acc = accuracy(logits, labels)

                metrics.update(logits, labels)

                val_loop.set_postfix(val_loss=f"{loss.item():.4f}", val_acc=f"{batch_acc*100:.1f}%")
        
        val_results = metrics.compute()
        epoch_val_loss = val_loss / len(val_dl.dataset)
        
        val_acc = val_results['acc'].item()
        val_f1 = val_results['f1'].item()
        val_precision = val_results['precision'].item()
        val_recall = val_results['recall'].item()

        metrics.reset()

        print(f"Epoch {epoch+1}/{num_epochs} train: Loss: {epoch_train_loss:.3f} | Acc: {epoch_train_acc*100:.1f}")
        print(f"Epoch {epoch+1}/{num_epochs} val: Loss: {epoch_val_loss:.3f} | Acc: {val_acc*100:.1f}")
        print(f"Precision: {val_precision*100:.2f} | Recall: {val_recall*100:.2f} | F1-Score: {val_f1*100:.2f}")
        print(f"Lr: {current_lr:.8f}")

        history.append({
            'epoch': epoch + 1,
            'train_loss': epoch_train_loss,
            'train_acc': epoch_train_acc,
            'val_loss': epoch_val_loss,
            'val_acc': val_acc,
            'val_f1': val_f1,
            'val_precision': val_precision,
            'val_recall': val_recall
        })

        pd.DataFrame(history).to_csv("training_log_torchmetrics.csv", index=False)

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), "models/v8_best_model_107.pth")
            print(f"New best model saved! F1: {val_f1*100:.2f}%\n")

    return history

def main():
    # model_name = "v5_best_model.pth"
    # save_path = SAVE_MODEL_DIR / model_name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataloader, val_dataloader, classes = get_dataloaders(32)
    num_classes = len(classes)

    model = FoodClassifier(num_classes).to(device)
    # state_dict = torch.load(save_path, map_location=device)
    # model.load_state_dict(state_dict)
    epochs = 70

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        params=model.parameters(), 
        lr=0.001,
        weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)


    train(model, epochs, loss_fn, optimizer, train_dataloader, val_dataloader, device, scheduler, num_classes)

if __name__ == "__main__":
    main()