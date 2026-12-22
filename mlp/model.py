import numpy as np

from .layers import Layer
from .losses import Loss
from .optim import Optimizer


class Sequential(Layer):
    """Соединяет слои в заданном порядке. Сама сеть тоже может быть слоем."""

    def __init__(self, *layers: Layer):
        if not layers:
            raise ValueError("Добавьте в модель хотя бы один слой")
        if not all(isinstance(layer, Layer) for layer in layers):
            raise TypeError("Sequential принимает экземпляры Layer")
        self.layers = layers
        ids = [id(layer) for layer in self.modules()]
        if len(set(ids)) != len(ids):
            raise ValueError(
                "Слой запоминает вход. Создайте отдельный экземпляр для каждой позиции"
            )

    def modules(self):
        yield self
        for layer in self.layers:
            yield from layer.modules()

    def parameters(self):
        return tuple(p for layer in self.layers for p in layer.parameters())

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def fit(
        self,
        x,
        y,
        *,
        loss: Loss,
        optimizer: Optimizer,
        epochs: int,
        batch_size: int | None = None,
        seed: int | None = None,
    ) -> list[float]:
        """После каждой эпохи записывает ошибку на всей обучающей выборке."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 2 or y.ndim != 2 or not x.size or not y.size or len(x) != len(y):
            raise ValueError(
                "X и Y должны быть непустыми матрицами с одинаковым числом строк"
            )
        if set(optimizer.params) != set(self.parameters()):
            raise ValueError("Создайте оптимизатор с параметрами этой модели")
        if batch_size is None:
            batch_size = len(x)
        for n in (epochs, batch_size):
            if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
                raise ValueError(
                    "Число эпох и размер батча должны быть целыми и больше нуля"
                )
        batch_size = int(batch_size)

        rng = np.random.default_rng(seed)
        history = []
        order = np.arange(len(x))
        for _ in range(epochs):
            if batch_size < len(x):
                rng.shuffle(order)
            for start in range(0, len(x), batch_size):
                batch = order[start : start + batch_size]
                optimizer.zero_grad()
                loss(self(x[batch]), y[batch])
                self.backward(loss.backward())
                optimizer.step()

            history.append(loss(self(x), y))
        return history
