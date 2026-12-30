import torch 
import torch.nn as nn
import math

class LeAI(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.embed = nn.Linear(n_features, 32)
        self.pos = nn.Parameter(torch.randn(30,32) * 0.02)
        self.drop = nn.Dropout(0.15)
        self.layer = nn.LayerNorm(32)
        self.attn = nn.MultiheadAttention(32, 4, dropout = 0.15, batch_first=True)
        self.gameattn = nn.MultiheadAttention(32, 4, dropout = 0.15, batch_first=True)
        self.layer2 = nn.LayerNorm(32)
        self.layer3 = nn.LayerNorm(32)
        self.layer4 = nn.LayerNorm(32)
        self.ff = nn.Sequential(nn.Linear(32,64), 
                                nn.ReLU(), 
                                nn.Linear(64,32), nn.Dropout(0.15))
        self.ff2 = nn.Sequential(nn.Linear(32,64), 
                                nn.ReLU(), 
                                nn.Linear(64,32), nn.Dropout(0.15))
        self.pool = nn.Linear(32, 1)
        self.head = nn.Sequential(
            nn.Linear(32, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1)
        )
        self.skip = nn.Linear(n_features, 1)
        nn.init.zeros_(self.skip.weight)


    def encode(self, x):
        x = self.embed(x)
        x = x + self.pos
        x = self.drop(x)
        h = self.layer(x)
        a, _ = self.attn(h,h,h)
        x = x + a 
        x = x + self.ff(self.layer2(x))
        scores = self.pool(x).squeeze(-1)
        weights = torch.softmax(scores, dim=1) 
        stock = (x * weights.unsqueeze(-1)).sum(dim=1)
        return team

    def forward(self, teams):
        #return self.skip(all_stocks[:, -1]).squeeze(-1) this is if you want to skip the attention layer
        a = self.encode(all_stocks)
        y = a.unsqueeze(0)
        y = self.layer3(y)
        y, _ = self.gameattn(y,y,y)
        y = y.squeeze(0)
        x = a + y
        x = x + self.ff2(self.layer4(x))
        x = self.head(x)
        h = self.skip(teams[:, -1])
        x = x+h
        x = x.squeeze(-1)
        return x
