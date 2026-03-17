import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time
import json
import psutil
from models.vit import VisionTransformer

device = "cpu"

# ======================
# Dataset
# ======================
transform = transforms.Compose([
    transforms.ToTensor()
])

test_dataset = datasets.CIFAR10(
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

# ======================
# Model
# ======================
model = VisionTransformer().to(device)
model.load_state_dict(torch.load("vit_model.pth", map_location=device))
model.eval()

criterion = nn.CrossEntropyLoss()

# ======================
# Model Info
# ======================
total_params = sum(p.numel() for p in model.parameters())
model_size_mb = total_params * 4 / (1024**2)

# ======================
# System Usage Before
# ======================
cpu_before = psutil.cpu_percent()
ram_before = psutil.virtual_memory().percent

# ======================
# Benchmark Start
# ======================
start_time = time.time()

correct = 0
total = 0
test_loss = 0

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

# ======================
# Metrics
# ======================
test_acc = 100 * correct / total
total_time = end_time - start_time
time_per_image = (total_time / total) * 1000
throughput = total / total_time

cpu_after = psutil.cpu_percent()
ram_after = psutil.virtual_memory().percent

# ======================
# Print Results
# ======================
print("\n===== BENCHMARK RESULTS =====")
print(f"Test Accuracy        : {test_acc:.2f}%")
print(f"Test Loss            : {test_loss:.4f}")
print(f"Total Inference Time : {total_time:.2f} sec")
print(f"Time per Image       : {time_per_image:.3f} ms")
print(f"Throughput           : {throughput:.2f} img/sec")

# ======================
# SAVE JSON AUTOMATICALLY
# ======================
results = {
    "model": "ViT_Basic",
    "dataset": "CIFAR10",
    "parameters": total_params,
    "model_size_mb": model_size_mb,
    "test_accuracy": test_acc,
    "test_loss": test_loss,
    "inference": {
        "total_time_sec": total_time,
        "time_per_image_ms": time_per_image,
        "throughput_img_per_sec": throughput
    },
    "system": {
        "cpu_start": cpu_before,
        "cpu_end": cpu_after,
        "ram_start": ram_before,
        "ram_end": ram_after
    }
}

with open("benchmark_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nBenchmark saved → benchmark_results.json")

