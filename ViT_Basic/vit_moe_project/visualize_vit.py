# visualize_vit.py

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from models.vit import ViT

device = "cpu"

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

dataset = datasets.CIFAR100(root="data", train=False, download=True, transform=transform)
img, _ = dataset[0]
img = img.unsqueeze(0).to(device)

model = ViT(num_classes=100).to(device)
model.load_state_dict(torch.load("outputs/vit/checkpoints/vit.pth", map_location=device))
model.eval()

with torch.no_grad():
    _, attn_maps = model(img)

attn = attn_maps[-1][0]      # [N, N]
cls_attn = attn[0, 1:]      # ignore CLS->CLS
cls_attn = cls_attn.reshape(8, 8).cpu()

plt.imshow(cls_attn)
plt.colorbar()
plt.title("ViT Attention Map")
plt.savefig("outputs/vit/plots/attention.png")
plt.show()
