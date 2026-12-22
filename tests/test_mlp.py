import unittest

import numpy as np
from numpy.testing import assert_allclose

from mlp import SGD, Activation, Adam, Linear, MSELoss, ReLU, Sequential, Sigmoid, Tanh


def numerical_gradient(array, objective, h=1e-5):
    result = np.empty_like(array)
    for index in np.ndindex(array.shape):
        value = array[index]
        array[index] = value + h
        right = objective()
        array[index] = value - h
        left = objective()
        array[index] = value
        result[index] = (right - left) / (2 * h)
    return result


class TestMLP(unittest.TestCase):
    def test_mse_averages_over_samples_and_outputs(self):
        loss = MSELoss()
        pred = np.array([[1.0, -2.0], [0.0, 2.0]])
        target = np.array([[-1.0, 2.0], [0.0, 0.0]])
        self.assertEqual(loss(pred, target), 6.0)
        assert_allclose(loss.backward(), [[1, -2], [0, 1]])
        with self.assertRaises(ValueError):
            loss.forward(pred, target[:, :1])

    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(7)
        model = Sequential(
            Linear(2, 3, rng=rng), Tanh(), Linear(3, 2, rng=rng), Sigmoid()
        )
        x = rng.normal(size=(5, 2))
        y = rng.normal(size=(5, 2))
        loss = MSELoss()
        loss(model(x), y)
        grad_x = model.backward(loss.backward())

        def objective():
            return np.mean((model(x) - y) ** 2)

        assert_allclose(grad_x, numerical_gradient(x, objective), atol=1e-7)
        for param in model.parameters():
            assert_allclose(
                param.grad, numerical_gradient(param.data, objective), atol=1e-7
            )

    def test_activations(self):
        x = np.array([[-2.0, 0.0, 3.0]])
        grad = np.array([[4.0, 1.0, -2.0]])
        relu = ReLU()
        assert_allclose(relu(x), [[0, 0, 3]])
        assert_allclose(relu.backward(grad), [[0, 0, -2]])
        cubic = Activation(lambda z: z**3, lambda z: 3 * z**2)
        assert_allclose(cubic(x), [[-8, 0, 27]])
        assert_allclose(cubic.backward(grad), [[48, 0, -54]])

    def test_sigmoid_on_large_inputs(self):
        sigmoid = Sigmoid()
        with np.errstate(over="raise"):
            assert_allclose(sigmoid([[-1000, 0, 1000]]), [[0, 0.5, 1]])
            assert_allclose(sigmoid.backward([[1, 1, 1]]), [[0, 0.25, 0]])

    def test_repeated_layer_or_parameter_is_rejected(self):
        layer = Linear(1, 1)
        with self.assertRaises(ValueError):
            Sequential(layer, Sequential(layer))
        with self.assertRaises(ValueError):
            SGD([layer.weight, layer.weight], lr=0.1)

    def test_backward_requires_forward(self):
        for layer in (Linear(1, 1), Tanh()):
            with self.assertRaises(RuntimeError):
                layer.backward([[1.0]])
        with self.assertRaises(RuntimeError):
            MSELoss().backward()

    def test_linear_accumulates_gradients_until_zero_grad(self):
        layer = Linear(2, 1)
        layer.weight.data[:] = [[1, -1]]
        layer.bias.data[:] = 2
        opt = SGD(layer.parameters(), lr=0.1)
        assert_allclose(layer(np.array([[3.0, 4.0]])), [[1]])
        assert_allclose(layer.backward(np.array([[2.0]])), [[2, -2]])
        layer(np.array([[1.0, 2.0]]))
        layer.backward(np.array([[-1.0]]))
        assert_allclose(layer.weight.grad, [[5, 6]])
        assert_allclose(layer.bias.grad, 1)
        assert_allclose(layer.weight.data, [[1, -1]])
        opt.step()
        assert_allclose(layer.weight.data, [[0.5, -1.6]])
        assert_allclose(layer.bias.data, 1.9)
        opt.zero_grad()
        assert_allclose(layer.weight.grad, 0)
        assert_allclose(layer.bias.grad, 0)

    def test_adam_corrects_both_moments(self):
        layer = Linear(1, 1)
        opt = Adam(layer.parameters(), lr=0.01)
        weight = layer.weight
        weight.data[:] = 0
        weight.grad[:] = 2
        opt.step()
        first = -0.01 * 2 / (2 + 1e-8)
        assert_allclose(weight.data, first)
        opt.zero_grad()
        weight.grad[:] = -1
        opt.step()
        mean = (0.9 * 2 - 1) / 1.9
        mean_square = (0.999 * 4 + 1) / 1.999
        assert_allclose(
            weight.data, first - 0.01 * mean / (np.sqrt(mean_square) + 1e-8)
        )

    def test_fit_linear_function_with_partial_last_batch(self):
        x = np.linspace(-1, 1, 21).reshape(-1, 1)
        y = 2 * x + 1
        model = Sequential(Linear(1, 1, rng=np.random.default_rng(3)))
        history = model.fit(
            x,
            y,
            loss=MSELoss(),
            optimizer=SGD(model.parameters(), lr=0.2),
            epochs=50,
            batch_size=8,
            seed=5,
        )
        self.assertEqual(len(history), 50)
        self.assertLess(history[-1], history[0])
        assert_allclose(model(np.array([[0.0], [0.75]])), [[1.0], [2.5]], atol=1e-5)
        self.assertAlmostEqual(history[-1], np.mean((model(x) - y) ** 2))

    def test_adam_fits_nonlinear_data(self):
        x = np.linspace(-1, 1, 31)[:, None]
        rng = np.random.default_rng(17)
        model = Sequential(Linear(1, 3, rng=rng), Tanh(), Linear(3, 1, rng=rng))
        model.fit(
            x,
            x**2,
            loss=MSELoss(),
            optimizer=Adam(model.parameters(), lr=0.01),
            epochs=1000,
        )
        test = (x[1:] + x[:-1]) / 2
        assert_allclose(model(test), test**2, atol=0.05)
