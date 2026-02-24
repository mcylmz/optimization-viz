"""Compare gradient-based methods (GD, Momentum, Adam) on the Rosenbrock function."""

import sys
from pathlib import Path

# Allow running from the examples/ directory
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

    runner = Runner(func=func, x0=x0, max_iter=300)
    runner.add("GD (lr=0.001)", GradientDescent, lr=0.001)
    runner.add("Momentum", MomentumGD, lr=0.001, momentum=0.9)
    runner.add("Adam", Adam, lr=0.05)

    print("Running gradient-based methods on Rosenbrock...")
    runner.run()

    # Static plots
    runner.plot_contour(save_path=out / "gradient_methods_contour.png")
    runner.plot_convergence(save_path=out / "gradient_methods_convergence.png")

    # Animations (uncomment to generate GIFs)
    # runner.animate_contour(save_path=out / "gradient_methods_contour.gif")
    # runner.animate_surface(save_path=out / "gradient_methods_surface.gif")

    plt.show()


if __name__ == "__main__":
    main()
