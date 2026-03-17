import json
import matplotlib.pyplot as plt

with open("moe_benchmark.json") as f:
    data = json.load(f)

metrics = ["accuracy","throughput","time_per_image"]
values = [data[m] for m in metrics]

plt.figure()
plt.bar(metrics,values)

plt.title("MoE Model Benchmark")
plt.savefig("moe_training.png")

print("Visualization saved -> moe_training.png")

