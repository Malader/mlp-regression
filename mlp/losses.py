import numpy as np


class MSELoss:
    """Средний квадрат ошибки по всем объектам и выходам."""

    def __init__(self):
        self._error = None

    def __call__(self, prediction, target):
        return self.forward(prediction, target)

    def forward(self, prediction, target):
        prediction = np.asarray(prediction, dtype=float)
        target = np.asarray(target, dtype=float)
        if prediction.shape != target.shape or not prediction.size:
            raise ValueError("Прогноз и цель должны быть непустыми и одной формы")
        self._error = prediction - target
        return float(np.mean(self._error**2))

    def backward(self):
        if self._error is None:
            raise RuntimeError("Перед backward нужен вызов forward")
        return 2 * self._error / self._error.size
