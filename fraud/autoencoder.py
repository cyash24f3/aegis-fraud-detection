import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn


def anomaly_scores(train, y, future):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    clean = train[y == 0]
    scaler = StandardScaler().fit(clean)
    x = torch.from_numpy(scaler.transform(clean))
    d = x.shape[1]
    net = nn.Sequential(
        nn.Linear(d, 16),
        nn.ReLU(),
        nn.Linear(16, 5),
        nn.ReLU(),
        nn.Linear(5, 16),
        nn.ReLU(),
        nn.Linear(16, d),
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(8):
        for batch in x[torch.randperm(len(x))].split(2048):
            optimizer.zero_grad()
            loss = (net(batch) - batch).square().mean()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        z = torch.from_numpy(scaler.transform(future))
        return np.log1p((net(z) - z).square().mean(dim=1).numpy())
