"""Demo: 3D surface visualization with Adam on multiple functions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt

from src.algorithms import Adam, MomentumGD
from src.functions import Ackley, Himmelblau
from src.runner import Runner


def main():
    out = Path(__file__).resolve().parent.parent / "images"
    out.mkdir(exist_ok=True)

    # --- Himmelblau 3D ---
    print("Himmelblau 3D surface...")
    runner = Runner(func=Himmelblau(), x0=[-4.0, 4.0], max_iter=150)
    runner.add("Adam", Adam, lr=0.1)
    runner.add("Momentum", MomentumGD, lr=0.01, momentum=0.9)
    runner.run()
    runner.plot_surface(save_path=out / "himmelblau_3d.png")

    # Uncomment to generate rotating animation:
    # runner.animate_surface(save_path=out / "himmelblau_3d.gif")

    # --- Ackley 3D ---
    print("\nAckley 3D surface...")
    runner2 = Runner(func=Ackley(), x0=[3.5, 3.5], max_iter=150)
    runner2.add("Adam", Adam, lr=0.1)
    runner2.run()
    runner2.plot_surface(save_path=out / "ackley_3d.png")

    plt.show()


if __name__ == "__main__":
    main()
