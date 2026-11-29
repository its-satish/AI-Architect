import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    def __init__(self, dim=64, patch=8):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, 16, dim))

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x + self.pos


class EncoderBlock(nn.Module):
    def __init__(self, dim=64, heads=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h)[0]
        return x + self.mlp(self.ln2(x))


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = PatchEmbed()
        self.encoder = nn.ModuleList([EncoderBlock() for _ in range(4)])
        self.norm = nn.LayerNorm(64)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        x = self.embed(x)
        for blk in self.encoder:
            x = blk(x)
        return self.head(self.norm(x).mean(dim=1))
