import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from models.vit_moe import VisionTransformerMoE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor()
])

train_dataset = datasets.CIFAR10(root="./data",train=True,
                                 download=True,transform=transform)

train_loader = DataLoader(train_dataset,batch_size=64,shuffle=True)

model = VisionTransformerMoE().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(),lr=3e-4)

EPOCHS = 15

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0

    for images,labels in tqdm(train_loader):
        images,labels = images.to(device),labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        loss = criterion(outputs,labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1} Loss {running_loss/len(train_loader):.4f}")

torch.save(model.state_dict(),"moe_model.pth")
print("MoE model saved successfully!")

