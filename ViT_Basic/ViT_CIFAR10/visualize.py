import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from models.vit import VisionTransformer

device = "cpu"

classes = [
'airplane','automobile','bird','cat','deer',
'dog','frog','horse','ship','truck'
]

transform = transforms.Compose([
    transforms.ToTensor()
])

dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

model = VisionTransformer()
model.load_state_dict(torch.load("vit_model.pth", map_location=device))
model.eval()

fig, axes = plt.subplots(2,5, figsize=(12,5))

for i in range(10):
    img, label = dataset[i]

    with torch.no_grad():
        output = model(img.unsqueeze(0))
        pred = output.argmax(1).item()

    ax = axes[i//5][i%5]
    ax.imshow(img.permute(1,2,0))
    ax.set_title(f"P:{classes[pred]}\nT:{classes[label]}")
    ax.axis('off')

plt.show()

