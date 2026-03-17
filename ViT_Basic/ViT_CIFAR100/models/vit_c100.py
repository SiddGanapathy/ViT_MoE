import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, embed_dim=128):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1,2)
        return x

class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=128, heads=8):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*2),
            nn.GELU(),
            nn.Linear(embed_dim*2, embed_dim)
        )

    def forward(self,x):
        a,_ = self.attn(x,x,x)
        x = self.norm1(x+a)
        x = self.norm2(x+self.mlp(x))
        return x

class VisionTransformerC100(nn.Module):
    def __init__(self, depth=6, embed_dim=128):
        super().__init__()
        self.patch = PatchEmbedding(embed_dim=embed_dim)
        num_patches = (32//4)**2

        self.cls = nn.Parameter(torch.randn(1,1,embed_dim))
        self.pos = nn.Parameter(torch.randn(1,num_patches+1,embed_dim))

        self.encoder = nn.Sequential(*[
            TransformerEncoder(embed_dim) for _ in range(depth)
        ])

        self.head = nn.Linear(embed_dim,100)

    def forward(self,x):
        B = x.size(0)
        x = self.patch(x)
        cls = self.cls.expand(B,-1,-1)
        x = torch.cat([cls,x],dim=1)
        x = x + self.pos
        x = self.encoder(x)
        return self.head(x[:,0])

