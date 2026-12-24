import torch
from torch import nn
import logging
log = logging.getLogger("fall")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HP = {"lr": 1e-3, "epochs": 200, "batch_size": 16}

class CNNAutoencoder(nn.Module):
    def __init__(self, in_ch=1):
        super().__init__()
        self.in_ch = in_ch
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 8, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        self.bottleneck = nn.Sequential(nn.Linear(8 * 28 * 28, 128), nn.Linear(128, in_ch * 28 * 28))
        self.decoder = nn.Sequential(
            nn.Conv2d(in_ch, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, in_ch, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.bottleneck(self.encoder(x)).view(-1, self.in_ch, 28, 28))


def train_autoencoder(X_train, seed, hp=HP):
    torch.manual_seed(seed)
    model = CNNAutoencoder(X_train.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    loss_fn = nn.MSELoss()
    data = torch.from_numpy(X_train).to(DEVICE)
    n, history = len(data), []
    for epoch in range(hp["epochs"]):
        perm = torch.randperm(n, device=DEVICE)
        total = 0.0
        for i in range(0, n, hp["batch_size"]):
            b = data[perm[i:i + hp["batch_size"]]]
            opt.zero_grad()
            loss = loss_fn(model(b), b)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        history.append(total / n)
        if (epoch + 1) % 50 == 0:
            log.debug("epoch %3d/%d loss=%.6f", epoch + 1, hp["epochs"], history[-1])
    return model, history


@torch.no_grad()
def reconstruction_scores(model, X_eval):
    model.eval()
    d = torch.from_numpy(X_eval).to(DEVICE)
    r = model(d)
    mse = ((r - d) ** 2).mean(dim=(1, 2, 3))
    cos = 1 - (d.flatten(1) * r.flatten(1)).sum(1) / (d.flatten(1).norm(dim=1) * r.flatten(1).norm(dim=1) + 1e-8)
    return mse.cpu().numpy(), cos.cpu().numpy()

