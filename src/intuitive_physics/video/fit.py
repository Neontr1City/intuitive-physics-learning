import torch
from torch import nn


def fit(seed, data, model):
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    generator = torch.Generator().manual_seed(seed + 100)
    h, q, y = data
    for _ in range(32):
        for ix in torch.randperm(len(y), generator=generator).split(256):
            logits, _ = model(h[ix], q[ix])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[ix])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return model.eval()
