"""Две сети восстанавливают косинус по 30 наблюдениям с шумом."""

import argparse
from pathlib import Path

import numpy as np

from mlp import SGD, Adam, Linear, MSELoss, Sequential, Tanh

EPOCHS = 3000


def signal(x):
    return np.cos(2 * np.pi * x)


def sample(rng, size):
    x = rng.random((size, 1))
    return x, signal(x) + rng.normal(0, 0.2, size=x.shape)


def make_model():
    # Обе сети должны начать с одинаковых весов.
    rng = np.random.default_rng(17)
    return Sequential(Linear(1, 3, rng=rng), Tanh(), Linear(3, 1, rng=rng))


def experiment():
    rng = np.random.default_rng(42)
    x, y = sample(rng, 30)
    x_test, y_test = sample(rng, 500)
    grid = np.linspace(0, 1, 400)[:, None]
    inputs = 2 * x - 1
    loss = MSELoss()

    # Прямую и обе сети обучаем на одной выборке.
    a, b = np.linalg.lstsq(np.c_[x, np.ones_like(x)], y, rcond=None)[0]
    print(f"MSE прямой на тесте = {loss(a * x_test + b, y_test):.5f}")
    print(f"MSE точного косинуса на тесте = {loss(signal(x_test), y_test):.5f}")
    print("MSE       До обучения   После обучения       Тест    Без шума")
    results = {}
    for method, lr in [(SGD, 0.05), (Adam, 0.01)]:
        model = make_model()
        initial = loss(model(inputs), y)
        history = model.fit(
            inputs,
            y,
            loss=loss,
            optimizer=method(model.parameters(), lr),
            epochs=EPOCHS,
        )
        test = loss(model(2 * x_test - 1), y_test)
        curve = model(2 * grid - 1)
        clean = loss(curve, signal(grid))
        name = method.__name__
        print(
            f"{name:<8} {initial:12.5f} {history[-1]:16.5f} {test:10.5f} {clean:10.5f}"
        )
        results[name] = curve, np.array(history)

    return x, y, grid, a * grid + b, results


def plot(x, y, grid, line, results, path):
    import matplotlib.pyplot as plt

    def panels(left, right):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        for ax, title in zip(axes, (left, right)):
            ax.set_title(title, loc="left", weight="bold", color="#163047", pad=14)
            ax.spines[:].set_visible(False)
            ax.tick_params(colors="#485866", length=0, pad=6)
            ax.grid(axis="y", color="#e2e8ed")
            ax.set_axisbelow(True)
        return fig, axes

    curves, (before, after) = panels("До обучения сети", f"После {EPOCHS} эпох")
    errors, (loss, residual) = panels(
        "MSE на обучающей выборке", "Отклонение от косинуса"
    )
    for ax in (before, after):
        ax.scatter(x, y, s=30, color="#8f9eaa", label="Данные")
        ax.plot(grid, signal(grid), ":", color="#253444", lw=2, label="cos(2πx)")
        ax.set(xlabel="x", ylabel="y", xlim=(-0.02, 1.02), ylim=(-1.15, 1.55))
    before.plot(grid, make_model()(2 * grid - 1), color="#7555a8", lw=2, label="Сеть")
    before.plot(grid, line, "--", color="#14796b", lw=2, label="Прямая")

    loss.set(xlabel="Эпоха", xscale="log", yscale="log")
    ticks = [n for n in (1, 10, 100, 1000) if n < EPOCHS] + [EPOCHS]
    loss.set_xticks(ticks, [str(n) for n in ticks])
    loss.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0,02", "0,05", "0,1", "0,2", "0,5"])
    loss.minorticks_off()
    residual.set(xlabel="x", ylabel="Прогноз минус cos(2πx)", xlim=(-0.02, 1.02))
    residual.axhline(0, color="#708393", lw=1)
    for ax in (before, after, residual):
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(lambda n, _: f"{n:g}".replace(".", ","))

    styles = {"SGD": ("#0067a1", "-"), "Adam": ("#c45118", "--")}
    for name, (curve, history) in results.items():
        color, style = styles[name]
        for ax, u, v in (
            (after, grid, curve),
            (loss, np.arange(1, len(history) + 1), history),
            (residual, grid, curve - signal(grid)),
        ):
            ax.plot(u, v, style, color=color, lw=2.2, label=name)

        below = np.flatnonzero(history < 0.05)
        if below.size:
            epoch = below[0] + 1
            loss.scatter(epoch, history[epoch - 1], color=color, zorder=3)
            loss.annotate(
                str(epoch),
                (epoch, history[epoch - 1]),
                xytext=(8, 4),
                textcoords="offset points",
                color=color,
                weight="bold",
            )

    for ax in (before, after):
        ax.legend(loc="upper center", ncol=2, frameon=False)
    for ax in (loss, residual):
        ax.legend(loc="upper right", frameon=False)

    path.parent.mkdir(parents=True, exist_ok=True)
    curves.savefig(path, dpi=160)
    errors.savefig(path.with_name(f"{path.stem}_errors{path.suffix}"), dpi=160)
    plt.close(curves)
    plt.close(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plot", type=Path, help="Сохранить прогноз и графики ошибок в два файла"
    )
    args = parser.parse_args()
    data = experiment()
    if args.plot:
        plot(*data, args.plot)
