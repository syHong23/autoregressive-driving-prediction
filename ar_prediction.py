"""
Autoregressive Video Frame Prediction for Driving Scenes
=========================================================
Predicts the next driving frame given a sequence of past frames.
This models the temporal dynamics of driving environments,
a core component of reactive world models.

Architecture: Convolutional encoder + Transformer temporal model + Decoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ---------------------------------------------------------------------------
# Synthetic Driving Video Dataset
# ---------------------------------------------------------------------------

class DrivingVideoDataset(Dataset):
    """
    Generates synthetic driving video sequences simulating ego-vehicle motion.
    Each sequence shows a vehicle moving along a road with dynamic scene elements.
    Replace with real driving video (e.g. nuScenes, Waymo, BDD100K) for production use.
    """
    def __init__(self, n_sequences=1000, seq_len=8, img_size=64):
        self.n_sequences = n_sequences
        self.seq_len = seq_len
        self.img_size = img_size

    def _make_sequence(self):
        frames = []
        # Simulate forward motion along a road
        road_cx = self.img_size // 2
        road_w = self.img_size // 3
        # Random vehicle positions
        vehicles = [(np.random.randint(road_cx - road_w//2 + 4, road_cx + road_w//2 - 4),
                     np.random.randint(0, self.img_size)) for _ in range(np.random.randint(1, 3))]
        speed = np.random.uniform(3, 8)

        for t in range(self.seq_len):
            img = np.zeros((self.img_size, self.img_size), dtype=np.float32)
            # Road
            img[:, road_cx - road_w//2: road_cx + road_w//2] = 0.35
            # Lane markings (scroll down with time)
            offset = int(t * speed) % 12
            for y in range(-offset, self.img_size, 12):
                if 0 <= y < self.img_size:
                    img[y:min(y+6, self.img_size), road_cx-2:road_cx+2] = 0.9
            # Vehicles (move toward ego with time)
            for vx, vy0 in vehicles:
                vy = int(vy0 + t * speed * 1.5) % self.img_size
                img[max(0,vy-4):min(vy+4,self.img_size),
                    max(0,vx-3):min(vx+3,self.img_size)] = 0.8
            frames.append(img)

        frames = np.stack(frames)  # (T, H, W)
        frames = torch.tensor(frames).unsqueeze(1)  # (T, 1, H, W)
        frames = (frames - 0.5) / 0.5  # normalize to [-1, 1]
        return frames

    def __len__(self):
        return self.n_sequences

    def __getitem__(self, idx):
        seq = self._make_sequence()
        context = seq[:-1]   # (T-1, 1, H, W)
        target = seq[1:]     # (T-1, 1, H, W) — next frames
        return context, target


# ---------------------------------------------------------------------------
# Model: ConvEncoder + Transformer + ConvDecoder
# ---------------------------------------------------------------------------

class ConvEncoder(nn.Module):
    """Encodes a single frame into a latent vector."""
    def __init__(self, in_ch=1, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 4, stride=2, padding=1),   # 32x32
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),       # 16x16
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),      # 8x8
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, latent_dim),
        )

    def forward(self, x):
        return self.net(x)


class ConvDecoder(nn.Module):
    """Decodes a latent vector back to a frame."""
    def __init__(self, latent_dim=128, out_ch=1):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 8 * 8)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),    # 32x32
            nn.ReLU(),
            nn.ConvTranspose2d(32, out_ch, 4, stride=2, padding=1), # 64x64
            nn.Tanh(),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 128, 8, 8)
        return self.net(h)


class TemporalTransformer(nn.Module):
    """Causal transformer over frame latents for autoregressive prediction."""
    def __init__(self, latent_dim=128, nhead=4, num_layers=2, max_len=16):
        super().__init__()
        self.pos_emb = nn.Embedding(max_len, latent_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=nhead,
            dim_feedforward=256, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, z_seq):
        # z_seq: (B, T, latent_dim)
        T = z_seq.shape[1]
        pos = torch.arange(T, device=z_seq.device)
        z = z_seq + self.pos_emb(pos).unsqueeze(0)
        # Causal mask: prevent attending to future frames
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=z_seq.device)
        return self.transformer(z, mask=mask, is_causal=True)


class AutoregressiveDrivingModel(nn.Module):
    """
    Full autoregressive model:
    - Encodes each frame to latent space
    - Applies causal transformer over the sequence
    - Decodes predicted next-frame latents
    """
    def __init__(self, latent_dim=128):
        super().__init__()
        self.encoder = ConvEncoder(latent_dim=latent_dim)
        self.temporal = TemporalTransformer(latent_dim=latent_dim)
        self.decoder = ConvDecoder(latent_dim=latent_dim)

    def forward(self, frames):
        # frames: (B, T, 1, H, W)
        B, T, C, H, W = frames.shape
        # Encode all frames
        z = self.encoder(frames.view(B * T, C, H, W)).view(B, T, -1)
        # Temporal modeling (causal)
        z_pred = self.temporal(z)
        # Decode predicted frames
        frames_pred = self.decoder(z_pred.view(B * T, -1)).view(B, T, C, H, W)
        return frames_pred

    @torch.no_grad()
    def predict_next(self, context_frames, n_future=4):
        """
        Autoregressively predict n_future frames from context.
        context_frames: (B, T_ctx, 1, H, W)
        """
        self.eval()
        generated = list(context_frames.unbind(dim=1))
        for _ in range(n_future):
            seq = torch.stack(generated, dim=1)
            pred = self.forward(seq)
            generated.append(pred[:, -1:, :, :, :].squeeze(1))
        return torch.stack(generated[len(context_frames[0]):], dim=1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(epochs=10, batch_size=16, lr=1e-3,
          device='cuda' if torch.cuda.is_available() else 'cpu'):
    print(f"Training on {device}")
    dataset = DrivingVideoDataset(n_sequences=1000, seq_len=8, img_size=64)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = AutoregressiveDrivingModel(latent_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for context, target in loader:
            context, target = context.to(device), target.to(device)
            pred = model(context)
            loss = F.mse_loss(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg = epoch_loss / len(loader)
        losses.append(avg)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg:.4f}")

    Path("outputs").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "outputs/ar_driving.pt")

    # Visualize autoregressive prediction
    model.eval()
    context, target = next(iter(loader))
    context = context[:1].to(device)  # single sequence
    with torch.no_grad():
        future = model.predict_next(context, n_future=4)

    fig, axes = plt.subplots(2, 7, figsize=(14, 4))
    for i in range(7):
        if i < context.shape[1]:
            axes[0, i].imshow(context[0, i, 0].cpu().numpy(), cmap='gray')
            axes[0, i].set_title(f"Context t={i}")
        axes[0, i].axis('off')
    for i in range(min(4, future.shape[1])):
        axes[1, i].imshow(future[0, i, 0].cpu().numpy(), cmap='gray')
        axes[1, i].set_title(f"Pred t={i+7}")
        axes[1, i].axis('off')
    for i in range(4, 7):
        axes[1, i].axis('off')
    plt.suptitle("Autoregressive Frame Prediction")
    plt.tight_layout()
    plt.savefig("outputs/ar_prediction.png", dpi=150)
    print("Saved to outputs/ar_prediction.png")
    return model


if __name__ == "__main__":
    train(epochs=10)
