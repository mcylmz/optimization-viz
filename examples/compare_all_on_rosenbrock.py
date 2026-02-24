"""Compare all five algorithms on the Rosenbrock function."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt

from src.algorithms import Adam, GradientDescent, MomentumGD, ParticleSwarm, SimulatedAnnealing
from src.functions import Rosenbrock
from src.runner import Runner


def main():
    out = Path(__file__).resolve().parent.parent / "images"
    out.mkdir(exist_ok=True)

    func = Rosenbrock()
    x0 = [-1.5, 1.5]

    runner = Runner(func=func, x0=x0, max_iter=300)
    runner.add("GD", GradientDescent, lr=0.001)
    runner.add("Momentum", MomentumGD, lr=0.001, momentum=0.9)
    runner.add("Adam", Adam, lr=0.05)
    runner.add("SA", SimulatedAnnealing, temp=10.0, cooling_rate=0.97, step_size=0.3, seed=42)
    runner.add("PSO", ParticleSwarm, n_particles=20, seed=42)

    print("Running all algorithms on Rosenbrock...")
    runner.run()

    runner.plot_contour(save_path=out / "all_on_rosenbrock_contour.png")
    runner.plot_convergence(save_path=out / "all_on_rosenbrock_convergence.png")

    # Animations
    # runner.animate_contour(save_path=out / "all_on_rosenbrock_contour.gif")
    # runner.animate_combined(save_path=out / "all_on_rosenbrock_combined.gif")

    plt.show()


if __name__ == "__main__":
    main()
