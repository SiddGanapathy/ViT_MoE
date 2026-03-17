import torch
import torch.nn as nn
import torch.nn.functional as F

class MoE(nn.Module):
    def __init__(self, embed_dim=128, experts=4):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim*2),
                nn.GELU(),
                nn.Linear(embed_dim*2, embed_dim)
            ) for _ in range(experts)
        ])
        self.gate = nn.Linear(embed_dim, experts)

    def forward(self,x):
        gate_scores = F.softmax(self.gate(x),dim=-1)
        out = 0
        for i,e in enumerate(self.experts):
            out = out + e(x)*gate_scores[...,i:i+1]
        return out

class EncoderMoE(nn.Module):
    def __init__(self, embed_dim=128, heads=8):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim,heads,batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.moe = MoE(embed_dim)

    def forward(self,x):
        a,_ = self.attn(x,x,x)
        x = self.norm1(x+a)
        x = self.norm2(x+self.moe(x))
        return x

class VisionTransformerMoEC100(nn.Module):
    def __init__(self,depth=6,embed_dim=128):
        super().__init__()
        self.patch = nn.Conv2d(3,embed_dim,4,4)
        num_patches=(32//4)**2

        self.cls=nn.Parameter(torch.randn(1,1,embed_dim))
        self.pos=nn.Parameter(torch.randn(1,num_patches+1,embed_dim))

        self.encoder=nn.Sequential(*[
            EncoderMoE(embed_dim) for _ in range(depth)
        ])

        self.head=nn.Linear(embed_dim,100)

    def forward(self,x):
        B=x.size(0)
        x=self.patch(x).flatten(2).transpose(1,2)
        cls=self.cls.expand(B,-1,-1)
        x=torch.cat([cls,x],dim=1)
        x=x+self.pos
        x=self.encoder(x)
        return self.head(x[:,0])

