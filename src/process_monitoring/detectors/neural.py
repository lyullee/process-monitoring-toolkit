"""Configurable neural model families built directly with the public PyTorch API."""

from __future__ import annotations
import numpy as np
from .base import Detector, matrix
from ..features import sequence_windows


def _torch():
    try:
        import torch
    except ImportError as e:
        raise ImportError("Install process-monitoring-toolkit[deep]") from e
    return torch


class AutoencoderDetector(Detector):
    def __init__(
        self,
        hidden=32,
        latent=8,
        epochs=20,
        batch_size=64,
        learning_rate=1e-3,
        variant="dense",
        noise_std=0.05,
        sparsity=1e-3,
        beta=1e-3,
        seed=0,
        warm_start=False,
    ):
        if variant not in {"dense", "sparse", "denoising", "variational"}:
            raise ValueError("unknown autoencoder variant")
        if min(hidden, latent, epochs, batch_size) < 1 or learning_rate <= 0:
            raise ValueError("positive network and optimization settings required")
        self.hidden, self.latent, self.epochs, self.batch_size = (
            hidden,
            latent,
            epochs,
            batch_size,
        )
        self.learning_rate, self.variant, self.noise_std = (
            learning_rate,
            variant,
            noise_std,
        )
        self.sparsity, self.beta, self.seed = sparsity, beta, seed
        self.warm_start = warm_start

    def fit(self, x, y=None):
        torch = _torch()
        nn = torch.nn
        a = matrix(x, minimum_rows=3)
        continuing = self.warm_start and hasattr(self, "encoder")
        if not continuing:
            self.center = a.mean(axis=0)
            self.scale = np.maximum(a.std(axis=0), 1e-6)
        elif a.shape[1] != len(self.center):
            raise ValueError("warm-start feature count changed")
        a = (a - self.center) / self.scale
        torch.manual_seed(self.seed)
        encoder = nn.Sequential(
            nn.Linear(a.shape[1], self.hidden),
            nn.ReLU(),
            nn.Linear(
                self.hidden, self.latent * (2 if self.variant == "variational" else 1)
            ),
        )
        decoder = nn.Sequential(
            nn.Linear(self.latent, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, a.shape[1]),
        )
        if not continuing:
            self.encoder, self.decoder = encoder, decoder
        self.encoder.train()
        self.decoder.train()
        parameters = list(self.encoder.parameters()) + list(self.decoder.parameters())
        optimizer = torch.optim.Adam(parameters, lr=self.learning_rate)
        data = torch.tensor(a, dtype=torch.float32)
        generator = torch.Generator().manual_seed(self.seed)
        self.loss_history = []
        for _ in range(self.epochs):
            total = 0.0
            for indices in torch.randperm(len(data), generator=generator).split(
                self.batch_size
            ):
                target = data[indices]
                source = (
                    target + torch.randn_like(target) * self.noise_std
                    if self.variant == "denoising"
                    else target
                )
                encoded = self.encoder(source)
                penalty = torch.tensor(0.0)
                if self.variant == "variational":
                    mean, logvar = encoded.chunk(2, dim=1)
                    logvar = logvar.clamp(-12, 12)
                    latent = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
                    penalty = self.beta * (
                        -0.5
                        * (1 + logvar - mean.square() - logvar.exp()).sum(dim=1).mean()
                    )
                else:
                    latent = encoded
                    if self.variant == "sparse":
                        penalty = self.sparsity * latent.abs().mean()
                loss = (self.decoder(latent) - target).square().mean() + penalty
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(indices)
            self.loss_history.append(total / len(data))
        self.encoder.eval()
        self.decoder.eval()
        return self

    def contributions(self, x):
        torch = _torch()
        a = (matrix(x) - self.center) / self.scale
        with torch.no_grad():
            encoded = self.encoder(torch.tensor(a, dtype=torch.float32))
            if self.variant == "variational":
                encoded = encoded[:, : self.latent]
            reconstructed = self.decoder(encoded).numpy()
        return (a - reconstructed) ** 2

    def score_samples(self, x):
        return self.contributions(x).mean(axis=1)


class SequenceDetector(Detector):
    sequence = True

    def __init__(
        self,
        architecture="lstm",
        window=24,
        hidden=16,
        epochs=10,
        batch_size=64,
        learning_rate=1e-3,
        seed=0,
        adjacency=None,
        spatial_shape=None,
        max_gap_s=None,
        max_train_windows=20000,
    ):
        choices = {
            "rnn",
            "lstm",
            "gru",
            "cnn",
            "tcn",
            "transformer",
            "cnn_lstm",
            "lstm_autoencoder",
            "graph_conv",
            "graph_attention",
            "graphsage",
            "conv_lstm",
            "resnet",
        }
        if (
            architecture not in choices
            or window < 2
            or min(hidden, epochs, batch_size) < 1
            or learning_rate <= 0
        ):
            raise ValueError("invalid sequence architecture or training settings")
        self.architecture, self.window, self.hidden = architecture, window, hidden
        self.epochs, self.batch_size, self.learning_rate, self.seed = (
            epochs,
            batch_size,
            learning_rate,
            seed,
        )
        self.adjacency, self.spatial_shape, self.max_gap_s = (
            adjacency,
            spatial_shape,
            max_gap_s,
        )
        self.max_train_windows = max_train_windows

    def fit(self, x, y=None):
        raise ValueError(
            "temporal detectors require fit_batch(SignalBatch) or Monitor.fit"
        )

    def score_samples(self, x):
        raise ValueError(
            "temporal detectors require score_batch(SignalBatch) or Monitor.score"
        )

    def _build(self, d):
        torch = _torch()
        nn = torch.nn
        kind = self.architecture
        h = self.hidden
        length = self.window
        if kind in {"rnn", "lstm", "gru", "lstm_autoencoder", "cnn_lstm"}:
            recurrent = {"rnn": nn.RNN, "gru": nn.GRU}.get(kind, nn.LSTM)

            class Recurrent(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv = (
                        nn.Conv1d(d, d, 3, padding=2) if kind == "cnn_lstm" else None
                    )
                    self.rnn = recurrent(d, h, batch_first=True)
                    self.head = nn.Linear(
                        h, d * length if kind == "lstm_autoencoder" else d
                    )

                def forward(self, x):
                    if self.conv is not None:
                        x = torch.relu(
                            self.conv(x.transpose(1, 2))[:, :, : x.shape[1]]
                        ).transpose(1, 2)
                    out, _ = self.rnn(x)
                    out = self.head(out[:, -1])
                    return (
                        out.reshape(-1, length, d)
                        if kind == "lstm_autoencoder"
                        else out
                    )

            return Recurrent()
        if kind in {"cnn", "tcn", "resnet"}:

            class Convolutional(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.a = nn.Conv1d(d, h, 3, padding=2)
                    self.b = nn.Conv1d(
                        h,
                        h,
                        3,
                        padding=4 if kind == "tcn" else 2,
                        dilation=2 if kind == "tcn" else 1,
                    )
                    self.head = nn.Linear(h, d)
                    self.skip = nn.Conv1d(d, h, 1) if kind == "resnet" else None

                def forward(self, x):
                    n = x.shape[1]
                    z = torch.relu(self.a(x.transpose(1, 2))[:, :, :n])
                    z = torch.relu(self.b(z)[:, :, :n])
                    if self.skip is not None:
                        z = torch.relu(z + self.skip(x.transpose(1, 2)))
                    return self.head(z[:, :, -1])

            return Convolutional()
        if kind == "transformer":
            if h % 2:
                raise ValueError("transformer hidden size must be divisible by two")

            class Attention(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.project = nn.Linear(d, h)
                    self.position = nn.Parameter(torch.zeros(1, length, h))
                    self.encoder = nn.TransformerEncoder(
                        nn.TransformerEncoderLayer(
                            h, 2, dim_feedforward=h * 2, dropout=0, batch_first=True
                        ),
                        num_layers=1,
                    )
                    self.head = nn.Linear(h, d)

                def forward(self, x):
                    z = self.project(x) + self.position[:, : x.shape[1]]
                    mask = torch.triu(
                        torch.ones(
                            x.shape[1], x.shape[1], device=x.device, dtype=torch.bool
                        ),
                        diagonal=1,
                    )
                    return self.head(self.encoder(z, mask=mask)[:, -1])

            return Attention()
        if kind in {"graph_conv", "graph_attention", "graphsage"}:
            adjacency = np.asarray(self.adjacency, dtype=float)
            if (
                adjacency.shape != (d, d)
                or not np.isfinite(adjacency).all()
                or (adjacency < 0).any()
            ):
                raise ValueError(
                    "graph models require an explicit finite nonnegative adjacency[d,d]"
                )
            adjacency = adjacency + np.eye(d)
            adjacency /= adjacency.sum(axis=1, keepdims=True)

            class Graph(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.register_buffer(
                        "adj", torch.tensor(adjacency, dtype=torch.float32)
                    )
                    self.project = nn.Linear(length - 1, h)
                    self.message = nn.Linear(h * 2 if kind == "graphsage" else h, h)
                    self.query = nn.Linear(h, h, bias=False)
                    self.key = nn.Linear(h, h, bias=False)
                    self.head = nn.Linear(h, 1)

                def forward(self, x):
                    z = torch.relu(self.project(x.transpose(1, 2)))
                    if kind == "graph_attention":
                        weight = (self.query(z) @ self.key(z).transpose(1, 2)) / h**0.5
                        weight = weight.masked_fill(
                            self.adj[None] == 0, float("-inf")
                        ).softmax(dim=-1)
                        neighbor = weight @ z
                    else:
                        neighbor = self.adj @ z
                    message = (
                        torch.cat([z, neighbor], dim=-1)
                        if kind == "graphsage"
                        else neighbor
                    )
                    return self.head(torch.relu(self.message(message))).squeeze(-1)

            return Graph()
        if kind == "conv_lstm":
            shape = self.spatial_shape
            if not shape or len(shape) != 2 or np.prod(shape) != d:
                raise ValueError(
                    "ConvLSTM requires spatial_shape=(height,width) matching the ordered channels"
                )
            height, width = shape

            class SpatialRecurrent(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.gates = nn.Conv2d(1 + h, 4 * h, 3, padding=1)
                    self.head = nn.Conv2d(h, 1, 1)

                def forward(self, x):
                    hidden = x.new_zeros(len(x), h, height, width)
                    cell = hidden.clone()
                    for step in x.unbind(dim=1):
                        image = step.reshape(-1, 1, height, width)
                        i, f, o, g = self.gates(
                            torch.cat([image, hidden], dim=1)
                        ).chunk(4, dim=1)
                        cell = f.sigmoid() * cell + i.sigmoid() * g.tanh()
                        hidden = o.sigmoid() * cell.tanh()
                    return self.head(hidden).reshape(-1, d)

            return SpatialRecurrent()
        raise ValueError("unknown architecture")

    def _windows(self, batch):
        x, indices = sequence_windows(batch, self.window, max_gap_s=self.max_gap_s)
        if not len(indices):
            return x, indices
        return (x - self.center) / self.scale, indices

    def fit_batch(self, batch, labels=None):
        torch = _torch()
        nn = torch.nn
        good = batch.values[batch.valid.all(axis=1)]
        if len(good) < self.window:
            raise ValueError("not enough valid observations")
        self.center = good.mean(axis=0)
        self.scale = np.maximum(good.std(axis=0), 1e-6)
        x, indices = self._windows(batch)
        if not len(indices):
            raise ValueError(
                "no complete training sequence inside the declared episode/gap boundaries"
            )
        rng = np.random.default_rng(self.seed)
        if len(x) > self.max_train_windows:
            x = x[np.sort(rng.choice(len(x), self.max_train_windows, replace=False))]
        torch.manual_seed(self.seed)
        self.model = self._build(good.shape[1])
        data = torch.tensor(x, dtype=torch.float32)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        generator = torch.Generator().manual_seed(self.seed)
        self.loss_history = []
        reconstruction = self.architecture == "lstm_autoencoder"
        for _ in range(self.epochs):
            total = 0.0
            for ids in torch.randperm(len(data), generator=generator).split(
                self.batch_size
            ):
                sample = data[ids]
                source = sample if reconstruction else sample[:, :-1]
                target = sample if reconstruction else sample[:, -1]
                loss = nn.functional.mse_loss(self.model(source), target)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5)
                optimizer.step()
                total += float(loss.detach()) * len(ids)
            self.loss_history.append(total / len(data))
        self.model.eval()
        return self

    def score_batch(self, batch):
        torch = _torch()
        x, indices = self._windows(batch)
        scores = np.full(len(batch.time_s), np.nan)
        if not len(indices):
            return scores
        reconstruction = self.architecture == "lstm_autoencoder"
        with torch.no_grad():
            for start in range(0, len(x), self.batch_size):
                sample = torch.tensor(
                    x[start : start + self.batch_size], dtype=torch.float32
                )
                target = sample if reconstruction else sample[:, -1]
                predicted = self.model(sample if reconstruction else sample[:, :-1])
                error = (predicted - target).square()
                score = (
                    error[:, -1].mean(dim=1) if reconstruction else error.mean(dim=1)
                )
                scores[indices[start : start + len(sample)]] = score.numpy()
        return scores


class GANDetector(Detector):
    """Normal-data GAN with latent reconstruction and discriminator scores.

    This compact implementation is a configurable research baseline. Query
    optimization changes only latent inputs, never generator parameters.
    """

    def __init__(
        self,
        latent=8,
        hidden=32,
        epochs=20,
        batch_size=64,
        learning_rate=1e-3,
        latent_steps=30,
        seed=0,
    ):
        if (
            min(latent, hidden, epochs, batch_size, latent_steps) < 1
            or learning_rate <= 0
        ):
            raise ValueError("positive GAN settings required")
        self.latent, self.hidden, self.epochs, self.batch_size = (
            latent,
            hidden,
            epochs,
            batch_size,
        )
        self.learning_rate, self.latent_steps, self.seed = (
            learning_rate,
            latent_steps,
            seed,
        )

    def fit(self, x, y=None):
        torch = _torch()
        nn = torch.nn
        a = matrix(x, minimum_rows=3)
        self.center = a.mean(axis=0)
        self.scale = np.maximum(a.std(axis=0), 1e-6)
        torch.manual_seed(self.seed)
        self.generator = nn.Sequential(
            nn.Linear(self.latent, self.hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(self.hidden, a.shape[1]),
        )
        self.discriminator = nn.Sequential(
            nn.Linear(a.shape[1], self.hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(self.hidden, 1),
        )
        go = torch.optim.Adam(self.generator.parameters(), lr=self.learning_rate)
        do = torch.optim.Adam(self.discriminator.parameters(), lr=self.learning_rate)
        data = torch.tensor((a - self.center) / self.scale, dtype=torch.float32)
        self.loss_history = []
        for _ in range(self.epochs):
            total = 0.0
            for ids in torch.randperm(len(data)).split(self.batch_size):
                real = data[ids]
                fake = self.generator(torch.randn(len(ids), self.latent))
                loss_d = (
                    nn.functional.softplus(-self.discriminator(real)).mean()
                    + nn.functional.softplus(self.discriminator(fake.detach())).mean()
                )
                do.zero_grad()
                loss_d.backward()
                do.step()
                loss_g = nn.functional.softplus(-self.discriminator(fake)).mean()
                go.zero_grad()
                loss_g.backward()
                go.step()
                total += float(loss_g.detach()) * len(ids)
            self.loss_history.append(total / len(data))
        self.generator.eval()
        self.discriminator.eval()
        for p in list(self.generator.parameters()) + list(
            self.discriminator.parameters()
        ):
            p.requires_grad_(False)
        return self

    def score_samples(self, x):
        torch = _torch()
        a = torch.tensor((matrix(x) - self.center) / self.scale, dtype=torch.float32)
        result = []
        for batch in a.split(self.batch_size):
            latent = torch.zeros(len(batch), self.latent, requires_grad=True)
            optimizer = torch.optim.Adam([latent], lr=0.05)
            for _ in range(self.latent_steps):
                loss = (self.generator(latent) - batch).square().sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                residual = (self.generator(latent) - batch).square().mean(dim=1)
                result.append(
                    (
                        residual
                        + torch.nn.functional.softplus(
                            -self.discriminator(batch)
                        ).squeeze(1)
                    ).numpy()
                )
        return np.concatenate(result)
