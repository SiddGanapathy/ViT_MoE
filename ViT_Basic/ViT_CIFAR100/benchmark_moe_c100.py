import torch
import torch.nn as nn
import time
import json
import psutil

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from models.vit_moe_c100 import VisionTransformerMoEC100

device = "cpu"

# =====================
# DATASET (NO RESIZE!)
# =====================
transform = transforms.Compose([
    transforms.ToTensor()
])

test_dataset = datasets.CIFAR100(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

# =====================
# MODEL
# =====================
model = VisionTransformerMoEC100().to(device)
model.load_state_dict(torch.load("moe_c100_model.pth", map_location=device))
model.eval()

criterion = nn.CrossEntropyLoss()

# =====================
# SYSTEM BEFORE
# =====================
cpu_before = psutil.cpu_percent()
ram_before = psutil.virtual_memory().percent

# =====================
# BENCHMARK
# =====================
correct = 0
total = 0
test_loss = 0

start_time = time.time()

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        test_loss += loss.item()

        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

end_time = time.time()

# =====================
# SYSTEM AFTER
# =====================
cpu_after = psutil.cpu_percent()
ram_after = psutil.virtual_memory().percent

# =====================
# RESULTS
# =====================
accuracy = 100 * correct / total
total_time = end_time - start_time
time_per_image = total_time / total
throughput = total / total_time

results = {
    "Test Accuracy": accuracy,
    "Test Loss": test_loss / len(test_loader),
    "Total Inference Time": total_time,
    "Time per Image": time_per_image,
    "Throughput": throughput,
    "CPU Usage Before": cpu_before,
    "CPU Usage After": cpu_after,
    "RAM Usage Before": ram_before,
    "RAM Usage After": ram_after
}

with open("moe_c100_benchmark.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n===== MOE CIFAR100 BENCHMARK =====")
for k, v in results.items():
    print(f"{k}: {v}")

