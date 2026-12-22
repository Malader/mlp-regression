"""Оптимизаторы меняют значения параметров только при вызове step()."""

from abc import ABC, abstractmethod

import numpy as np


class Optimizer(ABC):
    def __init__(self, parameters, lr):
        self.params = tuple(parameters)
        if not self.params:
            raise ValueError("Оптимизатору нужны параметры модели")
        if len(set(self.params)) != len(self.params):
            raise ValueError("Параметр передан оптимизатору дважды")
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("Скорость обучения должна быть положительной")
        self.lr = lr

    def zero_grad(self):
        for param in self.params:
            param.grad.fill(0)

    @abstractmethod
    def step(self):
        """Обновить параметры по накопленным градиентам."""


class SGD(Optimizer):
    def step(self):
        for param in self.params:
            param.data -= self.lr * param.grad


class Adam(Optimizer):
    def __init__(self, parameters, lr=0.001, *, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(parameters, lr)
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1 and eps > 0):
            raise ValueError("Коэффициенты Adam должны лежать в [0, 1), eps > 0")
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            m *= self.beta1
            m += (1 - self.beta1) * p.grad
            v *= self.beta2
            v += (1 - self.beta2) * p.grad**2
            # Поправка на то, что обе скользящие средние начинались с нуля.
            m_hat = m / (1 - self.beta1**self.t)
            v_hat = v / (1 - self.beta2**self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
