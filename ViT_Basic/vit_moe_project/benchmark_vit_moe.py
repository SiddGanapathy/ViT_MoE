# benchmark_vit_moe.py

import torch
import time
import json
import psutil
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.vit_moe import ViT_MoE
from utils import count_parameters
import os

device = "cpu"
os.makedirs("outputs/vit_moe/benchmarks", exist_ok=True)

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

test_data = datasets.CIFAR100(root="data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_data, batch_size=64)

model = ViT_MoE(num_classes=100).to(device)
model.load_state_dict(torch.load("outputs/vit_moe/checkpoints/vit_moe.pth", map_location=device))
model.eval()

correct = 0
total = 0

cpu_before = psutil.cpu_percent()

start = time.time()
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs, _ = model(imgs)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
end = time.time()

cpu_after = psutil.cpu_percent()

accuracy = 100 * correct / total
total_time = end - start
throughput = total / total_time

# Inference 100 runs
dummy = torch.randn(1,3,64,64).to(device)
start = time.time()
for _ in range(100):
    model(dummy)
end = time.time()

inf_time = end - start

results = {
    "model_name": "vit_moe",
    "dataset_name": "CIFAR100",
    "accuracy_percent": accuracy,
    "total_evaluation_time_sec": total_time,
    "throughput_images_per_sec": throughput,
    "inference_time_100_runs_sec": inf_time,
    "avg_inference_time_ms": (inf_time/100)*1000,
    "cpu_usage_before_percent": cpu_before,
    "cpu_usage_after_percent": cpu_after,
    "total_parameters": count_parameters(model),
    "input_shape": [1,3,64,64]
}

with open("outputs/vit_moe/benchmarks/vit_moe_benchmark.json", "w") as f:
    json.dump(results, f, indent=4)

print("MoE Benchmark saved.")

