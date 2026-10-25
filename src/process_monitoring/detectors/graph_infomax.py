"""Self-supervised graph embeddings with a frozen normal embedding reference."""

from __future__ import annotations
import numpy as np
from .neural import SequenceDetector, _torch


class GraphInfomaxDetector(SequenceDetector):
    """Contrast local graph embeddings with a corrupted node-feature assignment.

    The downstream novelty score is distance from normal node embeddings. This
    compact graph-series adaptation is not a claim of exact benchmark parity
    with a particular publication's architecture.
    """

    def __init__(
        self,
        adjacency,
        window=12,
        hidden=16,
        epochs=20,
        batch_size=64,
        learning_rate=1e-3,
        seed=0,
        max_gap_s=None,
        max_train_windows=20000,
    ):
        super().__init__(
            architecture="graph_conv",
            adjacency=adjacency,
            window=window,
            hidden=hidden,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
            max_gap_s=max_gap_s,
            max_train_windows=max_train_windows,
        )

    def fit_batch(self, batch, labels=None):
        torch = _torch()
        nn = torch.nn
        good = batch.values[batch.valid.all(axis=1)]
        d = good.shape[1]
        if d < 2:
            raise ValueError(
                "graph corruption requires at least two declared sensor nodes"
            )
        self.center = good.mean(axis=0)
        self.scale = np.maximum(good.std(axis=0), 1e-6)
        windows, indices = self._windows(batch)
        if len(indices) < 2:
            raise ValueError("normal graph sequences required")
        adjacency = np.asarray(self.adjacency, float)
        if (
            adjacency.shape != (d, d)
            or not np.isfinite(adjacency).all()
            or (adjacency < 0).any()
        ):
            raise ValueError(
                "explicit nonnegative adjacency matching channels required"
            )
        adjacency = adjacency + np.eye(d)
        adjacency /= adjacency.sum(axis=1, keepdims=True)
        rng = np.random.default_rng(self.seed)
        if len(windows) > self.max_train_windows:
            windows = windows[
                np.sort(rng.choice(len(windows), self.max_train_windows, replace=False))
            ]
        torch.manual_seed(self.seed)
        length = self.window
        hidden = self.hidden

        class GraphEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "adjacency", torch.tensor(adjacency, dtype=torch.float32)
                )
                self.project = nn.Linear(length, hidden)
                self.message = nn.Linear(hidden, hidden)
                self.discriminator = nn.Bilinear(hidden, hidden, 1)

            def forward(self, x):
                return torch.tanh(
                    self.message(
                        self.adjacency @ torch.relu(self.project(x.transpose(1, 2)))
                    )
                )

            def contrast(self, embedding, summary):
                return self.discriminator(
                    embedding, summary[:, None].expand_as(embedding)
                ).squeeze(-1)

        self.model = GraphEncoder()
        data = torch.tensor(windows, dtype=torch.float32)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.loss_history = []
        for _ in range(self.epochs):
            total = 0.0
            for ids in torch.randperm(len(data)).split(self.batch_size):
                source = data[ids]
                positive = self.model(source)
                summary = torch.sigmoid(positive.mean(dim=1))
                corrupted = self.model(source[:, :, torch.randperm(d)])
                loss = (
                    nn.functional.softplus(
                        -self.model.contrast(positive, summary)
                    ).mean()
                    + nn.functional.softplus(
                        self.model.contrast(corrupted, summary)
                    ).mean()
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(ids)
            self.loss_history.append(total / len(data))
        self.model.eval()
        with torch.no_grad():
            embeddings = torch.cat(
                [
                    self.model(block).reshape(len(block), -1)
                    for block in data.split(self.batch_size)
                ]
            ).numpy()
        self.embedding_center = embeddings.mean(axis=0)
        self.embedding_scale = np.maximum(embeddings.std(axis=0), 1e-3)
        return self

    def score_batch(self, batch):
        torch = _torch()
        windows, indices = self._windows(batch)
        scores = np.full(len(batch.time_s), np.nan)
        with torch.no_grad():
            for start in range(0, len(windows), self.batch_size):
                block = torch.tensor(
                    windows[start : start + self.batch_size], dtype=torch.float32
                )
                embedding = self.model(block).reshape(len(block), -1).numpy()
                scores[indices[start : start + len(block)]] = np.mean(
                    ((embedding - self.embedding_center) / self.embedding_scale) ** 2,
                    axis=1,
                )
        return scores
