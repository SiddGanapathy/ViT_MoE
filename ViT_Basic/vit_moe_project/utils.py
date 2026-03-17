# utils.py

import time
import torch


# ---------- Parameter Counter ----------

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------- Inference Timing ----------

def measure_inference_time(model, sample):
    model.eval()
    start = time.time()
    with torch.no_grad():
        for _ in range(100):
            model(sample)
    end = time.time()
    return end - start


# ---------- Power Measurement ----------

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
