import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import timm
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score
from PIL import Image
from pathlib import Path

# Config
DATA_DIR = 'dataset/train'
VAL_DIR = 'dataset/val'
OUTPUT_DIR = 'outputs'
BACKBONE = 'tf_efficientnet_b0'
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Dataset Loader
class SkinDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform=None):
        self.files = []
        self.labels = []
        self.transform = transform
        classes = sorted([d.name for d in Path(root).iterdir() if d.is_dir()])
        self.classes = classes
        for i, cls in enumerate(classes):
            for p in (Path(root) / cls).glob('*'):
                if p.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    self.files.append(str(p))
                    self.labels.append(i)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

# Transforms
train_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load data
train_ds = SkinDataset(DATA_DIR, transform=train_tf)
val_ds = SkinDataset(VAL_DIR, transform=val_tf)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# Model
class Classifier(nn.Module):
    def __init__(self, backbone=BACKBONE, num_classes=2):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0)
        self.fc = nn.Linear(self.backbone.num_features, num_classes)

    def forward(self, x):
        f = self.backbone(x)
        return self.fc(f)

model = Classifier().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# Training Loop
best_acc = 0.0
os.makedirs(OUTPUT_DIR, exist_ok=True)

for epoch in range(EPOCHS):
    model.train()
    train_losses = []
    preds, targets = [], []
    for x, y in tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}'):
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
        preds.extend(out.argmax(1).cpu().numpy())
        targets.extend(y.cpu().numpy())
    train_acc = accuracy_score(targets, preds)

    # Validation
    model.eval()
    val_preds, val_targets = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            val_preds.extend(out.argmax(1).cpu().numpy())
            val_targets.extend(y.cpu().numpy())
    val_acc = accuracy_score(val_targets, val_preds)

    print(f'Epoch {epoch+1}: TrainAcc={train_acc:.3f} ValAcc={val_acc:.3f}')

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({'model': model.state_dict(), 'classes': train_ds.classes},
                   os.path.join(OUTPUT_DIR, 'best_model.pth'))
        print('✅ Saved best model')

print('Training Done. Best Val Acc:', best_acc)
