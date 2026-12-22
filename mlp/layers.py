from abc import ABC, abstractmethod
from operator import index

import numpy as np


class Parameter:
    """Хранит веса или смещения вместе с их градиентами."""

    def __init__(self, data):
        self.data = np.array(data, dtype=float)
        self.grad = np.zeros_like(self.data)


class Layer(ABC):
    def __call__(self, x):
        return self.forward(x)

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Вычисляет выход слоя."""

    @abstractmethod
    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Получает градиент по выходу и возвращает градиент по входу."""

    def parameters(self) -> tuple[Parameter, ...]:
        return ()

    def modules(self):
        """Перечисляет сам слой и все вложенные в него слои."""
        yield self


class Linear(Layer):
    def __init__(self, in_features: int, out_features: int, *, rng=None):
        in_features, out_features = index(in_features), index(out_features)
        if in_features < 1 or out_features < 1:
            raise ValueError("Слою нужен хотя бы один вход и один выход")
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
        features = self.weight.data.shape[1]
        if x.ndim != 2 or x.shape[1] != features:
            raise ValueError(
                f"Форма входа должна быть (N, {features}), получено {x.shape}"
            )
        self._x = x
        return x @ self.weight.data.T + self.bias.data

    def backward(self, grad):
        if self._x is None:
            raise RuntimeError("Сначала вызовите forward")
        grad = np.asarray(grad, dtype=float)
        if grad.shape != (len(self._x), self.bias.data.size):
            raise ValueError("Формы градиента и выхода Linear должны совпадать")
        self.weight.grad += grad.T @ self._x
        self.bias.grad += grad.sum(axis=0)
        return grad @ self.weight.data


class Activation(Layer):
    """Функция и её производная получают один и тот же вход x."""

    def __init__(self, function, derivative):
        self._function = function
        self._derivative = derivative
        self._x = None

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        output = np.asarray(self._function(x), dtype=float)
        if output.shape != x.shape:
            raise ValueError("Поэлементная активация должна сохранять форму входа")
        self._x = x
        return output

    def backward(self, grad):
        if self._x is None:
            raise RuntimeError("Сначала вызовите forward")
        grad = np.asarray(grad, dtype=float)
        if grad.shape != self._x.shape:
            raise ValueError("Формы градиента и выхода активации должны совпадать")
        slope = np.asarray(self._derivative(self._x), dtype=float)
        if slope.ndim and slope.shape != grad.shape:
            raise ValueError(
                "Производная должна вернуть число или массив той же формы, что и вход"
            )
        return grad * slope


class ReLU(Activation):
    def __init__(self):
        super().__init__(lambda x: np.maximum(x, 0), lambda x: x > 0)


class Tanh(Activation):
    def __init__(self):
        super().__init__(np.tanh, lambda x: 1 - np.tanh(x) ** 2)


class Sigmoid(Activation):
    def __init__(self):
        def sigmoid(x):
            # Для x = -1000 прямое вычисление exp(-x) привело бы к переполнению.
            return np.exp(-np.logaddexp(0, -x))

        def derivative(x):
            s = sigmoid(x)
            return s * (1 - s)

        super().__init__(sigmoid, derivative)
