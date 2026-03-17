import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim)
        )

    def forward(self, x):
        return self.net(x)


class MoELayer(nn.Module):
    def __init__(self, embed_dim=64, num_experts=4, hidden_dim=128):
        super().__init__()

        self.num_experts = num_experts

        self.experts = nn.ModuleList([
            Expert(embed_dim, hidden_dim)
            for _ in range(num_experts)
        ])

        # Router / Gating Network
        self.gate = nn.Linear(embed_dim, num_experts)

    def forward(self, x):
        # x shape: (B, N, D)

        gate_scores = F.softmax(self.gate(x), dim=-1)

        expert_outputs = []

        for expert in self.experts:
            expert_outputs.append(expert(x))

        expert_outputs = torch.stack(expert_outputs, dim=-1)

        gate_scores = gate_scores.unsqueeze(-2)

        out = (expert_outputs * gate_scores).sum(-1)

        return out

