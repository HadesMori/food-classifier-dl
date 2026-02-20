import torch
from torchvision import transforms, datasets
from torch.utils.data import WeightedRandomSampler, DataLoader, Subset
from sklearn.model_selection import train_test_split
from config import DATA_DIR, BATCH_SIZE, IMAGE_SIZE
import numpy as np

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.TrivialAugmentWide(),
    transforms.RandomHorizontalFlip(0.5),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                            std=[0.229, 0.224, 0.225])
])

def get_dataloaders(batch_size=BATCH_SIZE):
    print(f"Downloading data from: {DATA_DIR}")

    base_dataset = datasets.ImageFolder(DATA_DIR)
    classes = base_dataset.classes
    targets = base_dataset.targets

    print(f"Found classes: {len(classes)}")
    print(f"Overall images: {len(targets)}")

    train_idx, val_idx = train_test_split(
        np.arange(len(targets)),
        test_size=0.2,
        shuffle=True,
        stratify=targets,
        random_state=42
    )

    train_ds = Subset(datasets.ImageFolder(DATA_DIR, transform=train_transform), train_idx)
    val_ds = Subset(datasets.ImageFolder(DATA_DIR, transform=val_transform), val_idx)


    train_targets = [targets[i] for i in train_idx]

    class_counts = np.bincount(train_targets)
    class_weights = 1. / class_counts

    sample_weights = [class_weights[t] for t in train_targets]
    sample_weights = torch.DoubleTensor(sample_weights)

    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)


    train_loader = DataLoader(
        dataset=train_ds,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        dataset=val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    return train_loader, val_loader, classes

if __name__ == "__main__":
    print("Testing dataloader.py...")
    tr, val, classes = get_dataloaders()
    images, labels = next(iter(tr))
    print(f"Batch shape: {images.shape}")
    print(f"Train batches: {len(tr)} | Val batches: {len(val)} | Classes: {len(classes)}")
    print("Success!")