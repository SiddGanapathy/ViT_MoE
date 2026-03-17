import torch
import torch.nn as nn

# ----------------------------
# Patch Embedding (same as ViT)
# ----------------------------
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=64):
        super().__init__()
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x


# ----------------------------
# MoE Feed Forward Layer
# ----------------------------
class MoE(nn.Module):
    def __init__(self, embed_dim, num_experts=4):
        super().__init__()

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim*2),
                nn.GELU(),
                nn.Linear(embed_dim*2, embed_dim)
            ) for _ in range(num_experts)
        ])

        self.gate = nn.Linear(embed_dim, num_experts)

    def forward(self, x):
        gate_scores = torch.softmax(self.gate(x), dim=-1)

        expert_outputs = torch.stack(
            [expert(x) for expert in self.experts], dim=-1
        )

        gate_scores = gate_scores.unsqueeze(2)

        out = (expert_outputs * gate_scores).sum(-1)
        return out


# ----------------------------
# Transformer Encoder (MoE)
# ----------------------------
class TransformerEncoderMoE(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.moe = MoE(embed_dim)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)

        x = self.norm2(x + self.moe(x))
        return x


# ----------------------------
# Vision Transformer + MoE
# ----------------------------
class VisionTransformerMoE(nn.Module):
    def __init__(self, img_size=32, patch_size=4, embed_dim=64,
                 depth=4, num_heads=4, num_classes=10):

        super().__init__()

        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)

        num_patches = (img_size // patch_size) ** 2

        self.cls_token = nn.Parameter(torch.randn(1,1,embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1,num_patches+1,embed_dim))

        self.encoder = nn.Sequential(
            *[TransformerEncoderMoE(embed_dim, num_heads)
              for _ in range(depth)]
        )

        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.shape[0]

        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B,-1,-1)
        x = torch.cat((cls_tokens,x),dim=1)

        x = x + self.pos_embed

        x = self.encoder(x)

        cls_out = x[:,0]
        out = self.head(cls_out)

        return out

