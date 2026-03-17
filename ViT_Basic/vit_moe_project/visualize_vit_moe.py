# visualize_vit_moe.py

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from models.vit_moe import ViT_MoE
import os

device = "cpu"
os.makedirs("outputs/vit_moe/plots", exist_ok=True)

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

dataset = datasets.CIFAR100(root="data", train=False, download=True, transform=transform)
img, _ = dataset[0]
img = img.unsqueeze(0).to(device)

model = ViT_MoE(num_classes=100).to(device)
model.load_state_dict(torch.load("outputs/vit_moe/checkpoints/vit_moe.pth", map_location=device))
model.eval()

with torch.no_grad():
    _, attn_maps = model(img)

attn = attn_maps[-1][0]
cls_attn = attn[0, 1:]
cls_attn = cls_attn.reshape(8, 8).cpu()

plt.imshow(cls_attn)
plt.colorbar()
plt.title("ViT+MoE Attention Map")
plt.savefig("outputs/vit_moe/plots/attention_moe.png")
plt.show()

