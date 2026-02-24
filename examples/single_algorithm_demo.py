"""Demo: run a single algorithm on different benchmark functions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt

from src.algorithms import Adam
from src.functions import Ackley, Himmelblau, Rastrigin, Rosenbrock
from src.runner import Runner


def main():
    out = Path(__file__).resolve().parent.parent / "images"
    out.mkdir(exist_ok=True)

    functions = [Rosenbrock(), Rastrigin(), Himmelblau(), Ackley()]
    start_points = {
        "Rosenbrock": [-1.5, 1.5],
        "Rastrigin": [3.0, 3.0],
        "Himmelblau": [-4.0, 4.0],
        "Ackley": [3.0, 3.0],
    }

    for func in functions:
        x0 = start_points[func.name]
        runner = Runner(func=func, x0=x0, max_iter=200)
        runner.add("Adam", Adam, lr=0.1)

        print(f"\n--- {func.name} ---")
        runner.run()
        runner.plot_contour(save_path=out / f"adam_on_{func.name.lower()}.png")

    plt.show()


if __name__ == "__main__":
    main()
