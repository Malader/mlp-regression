"""Полносвязный слой и поэлементные функции активации."""

from abc import ABC, abstractmethod

import numpy as np


class Parameter:
    """Значение обучаемого параметра и накопленный градиент."""

    def __init__(self, data):
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)


class Layer(ABC):
    def __call__(self, x):
        return self.forward(x)

    @abstractmethod
    def forward(self, x):
        """Вычислить выход слоя и запомнить данные для обратного прохода."""

    @abstractmethod
    def backward(self, grad):
        """Принять градиент по выходу и вернуть градиент по входу."""

    def parameters(self):
        return ()


class Linear(Layer):
    def __init__(self, in_features, out_features, *, rng=None):
        if in_features < 1 or out_features < 1:
            raise ValueError("Размеры слоя должны быть положительными")
        rng = np.random.default_rng(rng)
        limit = np.sqrt(6 / (in_features + out_features))
        weights = rng.uniform(-limit, limit, (out_features, in_features))
        self.weight = Parameter(weights)
        self.bias = Parameter(np.zeros(out_features))
        self._x = None

    def parameters(self):
        return self.weight, self.bias

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.weight.data.shape[1]:
            raise ValueError(
                f"Ожидается матрица с {self.weight.data.shape[1]} столбцами"
            )
        self._x = x
        return x @ self.weight.data.T + self.bias.data

    def backward(self, grad):
        if self._x is None:
            raise RuntimeError("Перед backward нужен вызов forward")
        grad = np.asarray(grad, dtype=float)
        if grad.shape != (len(self._x), len(self.bias.data)):
            raise ValueError("Размер градиента должен совпадать с размером выхода")
        self.weight.grad += grad.T @ self._x
        self.bias.grad += grad.sum(axis=0)
        return grad @ self.weight.data


class Activation(Layer):
    """Обе функции принимают вход слоя, до применения активации."""

    def __init__(self, function, derivative):
        self.function = function
        self.derivative = derivative
        self._x = None

    def forward(self, x):
        self._x = np.asarray(x, dtype=float)
        return self.function(self._x)

    def backward(self, grad):
        if self._x is None:
            raise RuntimeError("Перед backward нужен вызов forward")
        grad = np.asarray(grad, dtype=float)
        if grad.shape != self._x.shape:
            raise ValueError("Размер градиента должен совпадать с размером выхода")
        return grad * self.derivative(self._x)


class ReLU(Activation):
    def __init__(self):
        super().__init__(lambda x: np.maximum(x, 0), lambda x: x > 0)


class Tanh(Activation):
    def __init__(self):
        super().__init__(np.tanh, lambda x: 1 - np.tanh(x) ** 2)


class Sigmoid(Activation):
    def __init__(self):
        def sigmoid(x):
            # logaddexp вычисляет log(1 + exp(-x)) без переполнения.
            return np.exp(-np.logaddexp(0, -x))

        def derivative(x):
            s = sigmoid(x)
            return s * (1 - s)

        super().__init__(sigmoid, derivative)
