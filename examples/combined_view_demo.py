"""Demo: combined 3-panel view (2D contour + 3D surface + convergence)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt

from src.algorithms import Adam, GradientDescent, MomentumGD
from src.functions import Rosenbrock
from src.runner import Runner


def main():
    out = Path(__file__).resolve().parent.parent / "images"
    out.mkdir(exist_ok=True)

    func = Rosenbrock()
    x0 = [-1.5, 1.5]

    runner = Runner(func=func, x0=x0, max_iter=250)
    runner.add("GD", GradientDescent, lr=0.001)
    runner.add("Momentum", MomentumGD, lr=0.001, momentum=0.9)
    runner.add("Adam", Adam, lr=0.05)

    print("Running combined view demo on Rosenbrock...")
    runner.run()

    # Static combined view
    runner.plot_combined(save_path=out / "combined_static.png")

    # Animated combined view (uncomment to generate)
    # runner.animate_combined(save_path=out / "combined_animated.gif")

    plt.show()


if __name__ == "__main__":
    main()
