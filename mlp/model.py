import numpy as np

from .layers import Layer


class Sequential(Layer):
    """Последовательность слоёв с обучением на всей выборке или мини-батчах."""

    def __init__(self, *layers):
        if not layers:
            raise ValueError("В модели должен быть хотя бы один слой")
        self.layers = []
        for layer in layers:
            if isinstance(layer, Sequential):
                self.layers.extend(layer.layers)
            else:
                self.layers.append(layer)
        if len(set(self.layers)) != len(self.layers):
            raise ValueError(
                "Каждый слой хранит свой вход. Создайте отдельные экземпляры"
            )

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

    def fit(self, x, y, *, loss, optimizer, epochs, batch_size=None, seed=None):
        """Вернуть ошибку на всей обучающей выборке после каждой эпохи."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not len(x):
            raise ValueError("Нужны матрицы X и Y с одинаковым ненулевым числом строк")
        if optimizer.params != self.parameters():
            raise ValueError("Создайте оптимизатор с параметрами этой модели")
        if batch_size is None:
            batch_size = len(x)
        if epochs < 1 or batch_size < 1:
            raise ValueError("Число эпох и размер батча должны быть положительными")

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
