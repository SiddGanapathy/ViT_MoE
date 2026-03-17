import torch
import torch.nn as nn

# ----------------------------
# Patch Embedding
# ----------------------------
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=64):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)          # (B, embed_dim, H/P, W/P)
        x = x.flatten(2)         # (B, embed_dim, N)
        x = x.transpose(1, 2)    # (B, N, embed_dim)
        return x


# ----------------------------
# Transformer Encoder Block
# ----------------------------
class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4, mlp_ratio=2.0):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim)
        )

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = x + attn_out
        x = self.norm1(x)

        x = x + self.mlp(x)
        x = self.norm2(x)

        return x


# ----------------------------
# Vision Transformer
# ----------------------------
class VisionTransformer(nn.Module):
    def __init__(self, img_size=32, patch_size=4, embed_dim=64,
                 depth=4, num_heads=4, num_classes=10):

        super().__init__()

        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)

        num_patches = (img_size // patch_size) ** 2

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))

        self.encoder = nn.Sequential(
            *[TransformerEncoder(embed_dim, num_heads) for _ in range(depth)]
        )

        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.shape[0]

        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embed

        x = self.encoder(x)

        cls_out = x[:, 0]
        out = self.head(cls_out)

        return out

