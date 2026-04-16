import torch, timm, os
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from pathlib import Path
import numpy as np

# Config
MODEL_PATH = 'outputs/best_model.pth'
TEST_DIR = 'dataset/test'
IMAGE_SIZE = 224
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Dataset Loader
class TestDataset(torch.utils.data.Dataset):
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
tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load Data
test_ds = TestDataset(TEST_DIR, transform=tf)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=16, shuffle=False)

# Model class
class Classifier(nn.Module):
    def __init__(self, backbone='tf_efficientnet_b0', num_classes=2):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0)
        self.fc = nn.Linear(self.backbone.num_features, num_classes)

    def forward(self, x):
        f = self.backbone(x)
        return self.fc(f)

# Load Model
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
classes = ckpt.get('classes', ['normal', 'skin_cancer'])
model = Classifier(num_classes=len(classes)).to(DEVICE)
model.load_state_dict(ckpt['model'])
model.eval()

# Evaluation
from sklearn.metrics import accuracy_score, classification_report
preds, targets = [], []
with torch.no_grad():
    for x, y in test_loader:
        x = x.to(DEVICE)
        out = model(x)
        preds.extend(out.argmax(1).cpu().numpy())
        targets.extend(y.numpy())

acc = accuracy_score(targets, preds)
print('✅ Test Accuracy:', acc)
print(classification_report(targets, preds, target_names=classes))
