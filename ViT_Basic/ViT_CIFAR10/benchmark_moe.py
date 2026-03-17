import torch
import time
import json
import psutil
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn

from models.vit_moe import VisionTransformerMoE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor()
])

test_dataset = datasets.CIFAR10(root="./data",train=False,
                                download=True,transform=transform)

test_loader = DataLoader(test_dataset,batch_size=1,shuffle=False)

model = VisionTransformerMoE().to(device)
model.load_state_dict(torch.load("moe_model.pth"))
model.eval()

criterion = nn.CrossEntropyLoss()

correct = 0
total = 0
loss_total = 0

cpu_before = psutil.cpu_percent()
ram_before = psutil.virtual_memory().percent

start = time.time()

with torch.no_grad():
    for images,labels in test_loader:
        images,labels = images.to(device),labels.to(device)

        outputs = model(images)
        loss = criterion(outputs,labels)

        loss_total += loss.item()

        _,predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

end = time.time()

cpu_after = psutil.cpu_percent()
ram_after = psutil.virtual_memory().percent

results = {
    "accuracy":100*correct/total,
    "loss":loss_total/total,
    "total_time":end-start,
    "time_per_image":(end-start)/total,
    "throughput":total/(end-start),
    "cpu_before":cpu_before,
    "cpu_after":cpu_after,
    "ram_before":ram_before,
    "ram_after":ram_after
}

with open("moe_benchmark.json","w") as f:
    json.dump(results,f,indent=4)

print("MoE Benchmark saved -> moe_benchmark.json")

