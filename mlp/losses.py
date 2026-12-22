from abc import ABC, abstractmethod

import numpy as np


class Loss(ABC):
    def __call__(self, prediction, target):
        return self.forward(prediction, target)

    @abstractmethod
    def forward(self, prediction: np.ndarray, target: np.ndarray) -> float:
        """Оценивает ошибку прогноза."""

    @abstractmethod
    def backward(self) -> np.ndarray:
        """Возвращает градиент ошибки по прогнозу."""


class MSELoss(Loss):
    """Средний квадрат ошибки по всем объектам и выходам сети."""

    def __init__(self):
        self._error = None

    def forward(self, prediction, target):
        prediction = np.asarray(prediction, dtype=float)
        target = np.asarray(target, dtype=float)
        if prediction.shape != target.shape or not prediction.size:
            raise ValueError(
                "Прогноз и цель должны быть непустыми массивами одной формы"
            )
        self._error = prediction - target
        return float(np.mean(self._error**2))

    def backward(self):
        if self._error is None:
            raise RuntimeError("Сначала вызовите forward")
        return 2 * self._error / self._error.size
