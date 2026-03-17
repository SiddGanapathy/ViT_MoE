# train_vit_moe.py

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.vit_moe import ViT_MoE
from utils import count_parameters
import os

device = "cpu"

# ---------- Paths ----------
checkpoint_dir = "outputs/vit_moe/checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_path = os.path.join(checkpoint_dir, "vit_moe.pth")

# ---------- Dataset ----------
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

train_data = datasets.CIFAR100(
    root="data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# ---------- Model ----------
model = ViT_MoE(num_classes=100).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=3e-4)

print("Total parameters:", count_parameters(model))

# ---------- Resume if checkpoint exists ----------
start_epoch = 0
epochs = 10

if os.path.exists(checkpoint_path):
    print("Resuming from checkpoint...")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    # assume half done earlier
    start_epoch = 5

# ---------- Training ----------
for epoch in range(start_epoch, epochs):
    model.train()
    total_loss = 0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs, _ = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")

    # Save after every epoch
    torch.save(model.state_dict(), checkpoint_path)
    print("Checkpoint saved.")

print("MoE training complete.")

