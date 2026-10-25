"""Normal-data denoising diffusion baseline using standard PyTorch operations."""

from __future__ import annotations
import numpy as np
from .base import Detector, matrix
from .neural import _torch


class DiffusionDetector(Detector):
    """A compact denoiser with fixed, reproducible query perturbations.

    This model does not download pretrained weights. Its output is a
    reconstruction statistic, not a calibrated fault probability.
    """

    def __init__(
        self,
        hidden=32,
        steps=50,
        epochs=20,
        batch_size=64,
        learning_rate=1e-3,
        noise_levels=(0.2, 0.5, 0.8),
        seed=0,
    ):
        if (
            min(hidden, steps, epochs, batch_size) < 2
            or learning_rate <= 0
            or not noise_levels
            or any(not 0 < t < 1 for t in noise_levels)
        ):
            raise ValueError("invalid diffusion settings")
        self.hidden, self.steps, self.epochs, self.batch_size = (
            hidden,
            steps,
            epochs,
            batch_size,
        )
        self.learning_rate, self.noise_levels, self.seed = (
            learning_rate,
            noise_levels,
            seed,
        )

    def fit(self, x, y=None):
        torch = _torch()
        nn = torch.nn
        a = matrix(x, minimum_rows=3)
        self.center = a.mean(axis=0)
        self.scale = np.maximum(a.std(axis=0), 1e-6)
        torch.manual_seed(self.seed)
        self.model = nn.Sequential(
            nn.Linear(a.shape[1] + 1, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, a.shape[1]),
        )
        self.alpha_bar = torch.cumprod(
            1 - torch.linspace(1e-4, 0.02, self.steps), dim=0
        )
        data = torch.tensor((a - self.center) / self.scale, dtype=torch.float32)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.loss_history = []
        for _ in range(self.epochs):
            total = 0.0
            for ids in torch.randperm(len(data)).split(self.batch_size):
                source = data[ids]
                t = torch.randint(self.steps, (len(source),))
                ab = self.alpha_bar[t, None]
                noise = torch.randn_like(source)
                noisy = ab.sqrt() * source + (1 - ab).sqrt() * noise
                predicted = self.model(
                    torch.cat([noisy, t[:, None].float() / self.steps], dim=1)
                )
                loss = (predicted - noise).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(ids)
            self.loss_history.append(total / len(data))
        self.query_noise = torch.tensor(
            np.random.default_rng(self.seed).normal(
                size=(len(self.noise_levels), a.shape[1])
            ),
            dtype=torch.float32,
        )
        self.model.eval()
        return self

    def score_samples(self, x):
        torch = _torch()
        data = torch.tensor((matrix(x) - self.center) / self.scale, dtype=torch.float32)
        out = []
        with torch.no_grad():
            for batch in data.split(self.batch_size):
                error = batch.new_zeros(len(batch))
                for j, level in enumerate(self.noise_levels):
                    t = min(self.steps - 1, int(level * self.steps))
                    ab = self.alpha_bar[t]
                    noisy = ab.sqrt() * batch + (1 - ab).sqrt() * self.query_noise[j]
                    prediction = self.model(
                        torch.cat(
                            [noisy, batch.new_full((len(batch), 1), t / self.steps)],
                            dim=1,
                        )
                    )
                    reconstructed = (noisy - (1 - ab).sqrt() * prediction) / ab.sqrt()
                    error += (reconstructed - batch).square().mean(dim=1)
                out.append((error / len(self.noise_levels)).numpy())
        return np.concatenate(out)
