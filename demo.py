"""Сравнение SGD и Adam на задаче восстановления косинуса по шумным данным."""

import argparse
from pathlib import Path

import numpy as np

from mlp import SGD, Adam, Linear, MSELoss, Sequential, Tanh


def signal(x):
    return np.cos(2 * np.pi * x)


def sample(rng, size):
    x = rng.random((size, 1))
    noise = rng.normal(0, 0.2, size=x.shape)
    return x, signal(x) + noise


def make_model():
    # При каждом вызове обе матрицы весов будут теми же, что и у первой сети.
    rng = np.random.default_rng(17)
    return Sequential(Linear(1, 3, rng=rng), Tanh(), Linear(3, 1, rng=rng))


def experiment():
    rng = np.random.default_rng(42)
    x, y = sample(rng, 30)
    x_test, y_test = sample(rng, 500)
    grid = np.linspace(0, 1, 400)[:, None]
    inputs = 2 * x - 1
    results = {}

    print("MSE          Старт    Эпоха 100   Эпоха 3000     Тест    Без шума")
    for method, lr in [(SGD, 0.05), (Adam, 0.01)]:
        model = make_model()
        loss = MSELoss()
        initial = loss(model(inputs), y)
        history = model.fit(
            inputs, y, loss=loss, optimizer=method(model.parameters(), lr), epochs=3000
        )
        test = loss(model(2 * x_test - 1), y_test)
        curve = model(2 * grid - 1)
        clean = loss(curve, signal(grid))
        name = method.__name__
        print(
            f"{name:<8} {initial:10.5f} {history[99]:11.5f} {history[-1]:12.5f}"
            f" {test:10.5f} {clean:10.5f}"
        )
        results[name] = curve, history

    return x, y, grid, results


def plot(x, y, grid, results, path):
    import matplotlib.pyplot as plt

    fig, (fit, error) = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for ax in (fit, error):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bac5cd")
        ax.tick_params(colors="#485866", length=0, pad=6)
        ax.grid(axis="y", color="#e2e8ed")
        ax.set_axisbelow(True)

    fit.set_title("Прогноз после 3 000 эпох", loc="left", weight="bold", pad=14)
    fit.scatter(x, y, s=28, color="#8193a3", label="Выборка")
    fit.plot(grid, signal(grid), ":", color="#293747", lw=2, label="cos(2πx)")
    fit.set(xlabel="x", ylabel="y", xlim=(-0.02, 1.02))
    error.set_title("Ошибка на обучающей выборке", loc="left", weight="bold", pad=14)
    error.set(xlabel="Эпоха", ylabel="MSE", xscale="log", yscale="log")
    error.set_xticks([1, 10, 100, 1000, 3000], ["1", "10", "100", "1 000", "3 000"])
    error.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0,02", "0,05", "0,1", "0,2", "0,5"])
    error.minorticks_off()

    styles = {"SGD": ("#0067a1", "-"), "Adam": ("#c45118", "--")}
    for name, (curve, history) in results.items():
        color, style = styles[name]
        fit.plot(grid, curve, style, color=color, lw=2.2, label=name)
        error.plot(
            range(1, len(history) + 1), history, style, color=color, lw=2.2, label=name
        )
    fit.legend(loc="upper center", ncol=2, frameon=False)
    error.legend(loc="upper right", frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Сохранить график в указанный файл")
    args = parser.parse_args()
    data = experiment()
    if args.plot:
        plot(*data, args.plot)
