# train_vit.py
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from models.vit import ViT
from utils import count_parameters
from tqdm import tqdm

transform = T.Compose([
    T.Resize((64, 64)),
    T.ToTensor()
])

trainset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform)
trainloader = DataLoader(trainset, batch_size=64, shuffle=True)

model = ViT(num_classes=100)
print("Parameters:", count_parameters(model))

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

for epoch in range(5):
    loop = tqdm(trainloader)
    for img, label in loop:
        out, _ = model(img)
        loss = criterion(out, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loop.set_description(f"Epoch {epoch}")
        loop.set_postfix(loss=loss.item())

torch.save(model.state_dict(), "outputs/vit/checkpoints/vit.pth")
