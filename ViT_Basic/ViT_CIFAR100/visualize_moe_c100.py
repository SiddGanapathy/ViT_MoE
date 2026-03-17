import torch
import json
import matplotlib.pyplot as plt
import torchvision
import torchvision.transforms as transforms

from models.vit_moe_c100 import VisionTransformerMoEC100

# -----------------------
# LOAD BENCHMARK
# -----------------------
def load_benchmark(path):
    try:
        with open(path, "r") as f:
            data = json.load(f)
            print("\n===== BENCHMARK =====")
            for k, v in data.items():
                print(f"{k}: {v}")
    except:
        print("Benchmark file not found — skipping")


# -----------------------
# LABELS
# -----------------------
def get_labels():
    return torchvision.datasets.CIFAR100(
        root="./data",
        train=False,
        download=True
    ).classes


# -----------------------
# MAIN
# -----------------------
device = "cpu"

model = VisionTransformerMoEC100()
model.load_state_dict(torch.load("moe_c100_model.pth", map_location=device))
model.eval()

load_benchmark("moe_c100_benchmark.json")

transform = transforms.Compose([
    transforms.ToTensor()
])

testset = torchvision.datasets.CIFAR100(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

loader = torch.utils.data.DataLoader(testset, batch_size=8, shuffle=True)

images, labels = next(iter(loader))
outputs = model(images)

_, preds = torch.max(outputs, 1)
classes = get_labels()

# -----------------------
# PLOT
# -----------------------
plt.figure(figsize=(12,6))

for i in range(8):
    plt.subplot(2,4,i+1)
    img = images[i].permute(1,2,0)

    plt.imshow(img)
    plt.title(f"P:{classes[preds[i]]}\nT:{classes[labels[i]]}")
    plt.axis("off")

plt.tight_layout()
plt.savefig("moe_c100_prediction.png")
plt.show()

