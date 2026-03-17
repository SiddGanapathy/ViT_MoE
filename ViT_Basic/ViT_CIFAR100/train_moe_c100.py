import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets,transforms
from torch.utils.data import DataLoader
from models.vit_moe_c100 import VisionTransformerMoEC100

device="cpu"

train_ds=datasets.CIFAR100("./data",train=True,download=True,
        transform=transforms.ToTensor())
train_loader=DataLoader(train_ds,batch_size=64,shuffle=True)

model=VisionTransformerMoEC100().to(device)
opt=optim.Adam(model.parameters(),lr=1e-3)
crit=nn.CrossEntropyLoss()

for epoch in range(20):
    correct,total=0,0
    for x,y in train_loader:
        x,y=x.to(device),y.to(device)
        opt.zero_grad()
        out=model(x)
        loss=crit(out,y)
        loss.backward()
        opt.step()
        _,p=out.max(1)
        total+=y.size(0)
        correct+=p.eq(y).sum().item()
    print("Epoch",epoch+1,"TrainAcc",100*correct/total)

torch.save(model.state_dict(),"moe_c100_model.pth")
