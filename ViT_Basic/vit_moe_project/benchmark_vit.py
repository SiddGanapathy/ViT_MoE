# benchmark_vit.py

import torch
import time
import json
import psutil
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from models.vit import ViT
from utils import count_parameters, measure_inference_time


# ---------- Power Measurement Utilities ----------

def read_energy_uj():
    try:
        with open("/sys/class/powercap/intel-rapl:0/energy_uj", "r") as f:
            return int(f.read().strip())
    except:
        return None


def measure_power_and_time(func):
    start_energy = read_energy_uj()
    start_time = time.time()

    result = func()

    end_time = time.time()
    end_energy = read_energy_uj()

    elapsed_time = end_time - start_time

    if start_energy is not None and end_energy is not None:
        energy_joules = (end_energy - start_energy) / 1e6
        avg_power = energy_joules / elapsed_time
    else:
        avg_power = None

    return result, elapsed_time, avg_power


# ---------- Load Model ----------

model = ViT(num_classes=100)
model.load_state_dict(torch.load("outputs/vit/checkpoints/vit.pth"))
model.eval()

# ---------- Dataset for Evaluation ----------

transform = T.Compose([
    T.Resize((64, 64)),
    T.ToTensor()
])

testset = torchvision.datasets.CIFAR100(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

testloader = DataLoader(testset, batch_size=64)

# ---------- CPU usage before ----------

cpu_before = psutil.cpu_percent(interval=1)


# ---------- Evaluation Function ----------

def evaluate():
    correct = 0
    total = 0
    with torch.no_grad():
        for img, label in testloader:
            out, _ = model(img)
            pred = out.argmax(dim=1)
            correct += (pred == label).sum().item()
            total += label.size(0)
    return correct, total


# ---------- Run evaluation with power measurement ----------

(result, total_time, avg_power) = measure_power_and_time(evaluate)
correct, total = result

accuracy = 100 * correct / total
throughput = total / total_time

# ---------- Inference latency test ----------

sample = torch.randn(1, 3, 64, 64)
inference_time = measure_inference_time(model, sample)

# ---------- CPU usage after ----------

cpu_after = psutil.cpu_percent(interval=1)

# ---------- Prepare Benchmark JSON ----------

benchmark = {
    "model_name": "vit",
    "dataset_name": "CIFAR100",

    "accuracy_percent": accuracy,

    "total_evaluation_time_sec": total_time,
    "throughput_images_per_sec": throughput,

    "inference_time_100_runs_sec": inference_time,
    "avg_inference_time_ms": (inference_time / 100) * 1000,

    "cpu_usage_before_percent": cpu_before,
    "cpu_usage_after_percent": cpu_after,

    "avg_power_watts_during_eval": avg_power,

    "total_parameters": count_parameters(model),
    "input_shape": [1, 3, 64, 64]
}

# ---------- Save JSON ----------

with open("outputs/vit/benchmarks/vit_benchmark.json", "w") as f:
    json.dump(benchmark, f, indent=4)

print("\n✅ Benchmark complete. Saved to outputs/vit/benchmarks/vit_benchmark.json\n")
