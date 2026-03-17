# models/vit_moe.py

import torch
import torch.nn as nn
from einops import rearrange


# ---------- Patch Embedding ----------

class PatchEmbed(nn.Module):
    def __init__(self, img_size=64, patch_size=8, in_ch=3, dim=128):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, patch_size, patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = rearrange(x, 'b c h w -> b (h w) c')
        return x


# ---------- Attention (same as ViT) ----------

class Attention(nn.Module):
    def __init__(self, dim=128, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x):
        out, weights = self.attn(x, x, x)
        return out, weights


# ---------- Expert FFN ----------

class Expert(nn.Module):
    def __init__(self, dim=128, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim)
        )

    def forward(self, x):
        return self.net(x)


# ---------- MoE Layer ----------

class MoE(nn.Module):
    def __init__(self, num_experts=4, dim=128):
        super().__init__()
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])
        self.gate = nn.Linear(dim, num_experts)

    def forward(self, x):
        gate_scores = torch.softmax(self.gate(x), dim=-1)  # [B, N, E]

        outputs = []
        for i, expert in enumerate(self.experts):
            outputs.append(expert(x) * gate_scores[..., i:i+1])

        out = sum(outputs)
        return out


# ---------- Encoder Block with MoE ----------

class EncoderBlockMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.moe = MoE()
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(128)

    def forward(self, x):
        attn_out, weights = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.moe(self.norm2(x))
        return x, weights


# ---------- ViT + MoE ----------

class ViT_MoE(nn.Module):
    def __init__(self, num_classes=100):
        super().__init__()
        self.patch = PatchEmbed()
        self.cls = nn.Parameter(torch.randn(1, 1, 128))
        self.blocks = nn.ModuleList([EncoderBlockMoE() for _ in range(6)])
        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.patch(x)

        B = x.size(0)
        cls_tokens = self.cls.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        attn_maps = []
        for blk in self.blocks:
            x, weights = blk(x)
            attn_maps.append(weights)

        x = self.norm(x[:, 0])
        out = self.head(x)

        return out, attn_maps
