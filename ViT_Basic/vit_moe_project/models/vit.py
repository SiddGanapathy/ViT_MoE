# models/vit.py

import torch
import torch.nn as nn
from einops import rearrange


class PatchEmbed(nn.Module):
    def __init__(self, img_size=64, patch_size=8, in_ch=3, dim=128):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, patch_size, patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = rearrange(x, 'b c h w -> b (h w) c')
        return x


class Attention(nn.Module):
    def __init__(self, dim=128, heads=4):
        super().__init__()
        # IMPORTANT: nested name 'attn'
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x):
        out, weights = self.attn(x, x, x)
        return out, weights


class FFN(nn.Module):
    def __init__(self, dim=128, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim)
        )

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.ffn = FFN()
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(128)

    def forward(self, x):
        attn_out, weights = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, weights


class ViT(nn.Module):
    def __init__(self, num_classes=100):
        super().__init__()
        self.patch = PatchEmbed()
        self.cls = nn.Parameter(torch.randn(1, 1, 128))
        self.blocks = nn.ModuleList([EncoderBlock() for _ in range(6)])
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
