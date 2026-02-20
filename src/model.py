import torch
import torch.nn as nn

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block.
    Додає "увагу" до каналів: модель вчиться розуміти, які канали важливіші.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class ResidualBlock(nn.Module):
    """
    Покращений Residual Block з підтримкою зміни розмірності (stride).
    """
    def __init__(self, in_channels, out_channels, stride=1, use_se=True):
        super().__init__()
        
        # Головна гілка
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # SE Block
        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_channels)

        # Shortcut
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.use_se:
            out = self.se(out)
            
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class FoodClassifier(nn.Module):
    def __init__(self, num_classes=101):
        super().__init__()
    
        # 224x224 -> 112x112 -> 56x56
        self.initial = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Layer 1: 56x56, 64
        self.layer1 = nn.Sequential(
            ResidualBlock(64, 64, stride=1),
            ResidualBlock(64, 64, stride=1)
        )
        
        # Layer 2: 56x56 -> 28x28, 128 channels
        self.layer2 = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128, stride=1)
        )
        
        # Layer 3: 28x28 -> 14x14, 256 channels
        self.layer3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256, stride=1)
        )
        
        # Layer 4: 14x14 -> 7x7, 512 channels
        self.layer4 = nn.Sequential(
            ResidualBlock(256, 512, stride=2),
            ResidualBlock(512, 512, stride=1)
        )
        
        # --- Класифікатор (Head) ---
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2), 
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # x: [Batch, 3, 224, 224]
        
        x = self.initial(x) # -> [Batch, 64, 56, 56]
        
        x = self.layer1(x)  # -> [Batch, 64, 56, 56]
        x = self.layer2(x)  # -> [Batch, 128, 28, 28]
        x = self.layer3(x)  # -> [Batch, 256, 14, 14]
        x = self.layer4(x)  # -> [Batch, 512, 7, 7]
        
        x = self.avgpool(x) # -> [Batch, 512, 1, 1]
        x = self.fc(x)      # -> [Batch, num_classes]
        
        return x


if __name__ == "__main__":
    model = FoodClassifier(num_classes=101)
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}") 