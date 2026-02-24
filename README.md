# optimization-viz

Step-by-step visualization of how optimization algorithms navigate 2D benchmark functions. Watch gradient descent, momentum, Adam, simulated annealing, and particle swarm optimization find (or fail to find) the global minimum — rendered as contour maps, 3D surfaces, and convergence charts.

## Combined View

The showcase mode: contour map, 3D surface, and convergence plot animated in sync on the same figure.

![Combined view of GD, Momentum, and Adam on Rosenbrock](images/combined_static.png)

Three gradient-based optimizers race down the Rosenbrock valley. The contour panel shows their 2D paths, the surface panel places them on the 3D landscape, and the convergence panel tracks how quickly each one reduces the objective.

---

## Comparing All Algorithms

### Contour Paths

All five algorithms starting from the same point (-1.5, 1.5) on the Rosenbrock function:

![All algorithms on Rosenbrock contour](images/all_on_rosenbrock_contour.png)

- **GD** (red) barely moves — the small learning rate makes it crawl along the flat valley floor.
- **Momentum** (blue) overshoots early but builds up speed and carves a path toward the minimum.
- **Adam** (teal) adapts per-parameter learning rates but still progresses slowly on this function.
- **Simulated Annealing** (yellow) explores randomly, accepting worse solutions early, then settling as the temperature drops.
- **PSO** (orange) deploys a swarm of 20 particles — the global best converges to the exact minimum at (1, 1).

### Convergence

The same run viewed as function value vs iteration (log scale):

![All algorithms convergence on Rosenbrock](images/all_on_rosenbrock_convergence.png)

PSO reaches machine-precision accuracy (~10⁻¹⁴) by iteration 300. Momentum steadily drops to ~10⁻². GD and Adam plateau around ~4, stuck in the flat region of the valley. SA makes staircase-like jumps when it discovers better regions.

---

## Gradient-Based Methods

A closer look at just the three gradient-based optimizers:

### Contour Paths

![Gradient methods contour](images/gradient_methods_contour.png)

All three start at (-1.5, 1.5). Momentum's oscillations are visible as it bounces across the narrow valley, while GD and Adam take smoother but slower routes.

### Convergence

![Gradient methods convergence](images/gradient_methods_convergence.png)

Momentum's oscillations show up as the wavy blue line in the early iterations, but the accumulated velocity pays off — it converges orders of magnitude faster than vanilla GD or Adam at this learning rate.

---

## Benchmark Functions

Each function presents a different challenge. Here is Adam (lr=0.1) on all four:

### Rosenbrock — Narrow Curved Valley

![Adam on Rosenbrock](images/adam_on_rosenbrock.png)

The classic banana-shaped valley. The global minimum at (1, 1) is easy to find but hard to converge to precisely because the valley floor is nearly flat.

### Rastrigin — Many Local Minima

![Adam on Rastrigin](images/adam_on_rastrigin.png)

A cosine-modulated paraboloid with a grid of local minima. Adam gets trapped in a local minimum near its starting point (3, 3) — gradient-based methods struggle here because every direction leads to a local basin.

### Himmelblau — Four Global Minima

![Adam on Himmelblau](images/adam_on_himmelblau.png)

Four symmetric global minima, all with f = 0. Starting from (-4, 4), Adam finds the nearest one at (-2.81, 3.13). Which minimum you reach depends entirely on where you start.

### Ackley — Flat Plateau with Central Hole

![Adam on Ackley](images/adam_on_ackley.png)

A nearly flat outer region with a sharp spike down to zero at the origin. Adam gets stuck on the plateau — the gradients are tiny far from the center, giving the optimizer almost no signal to follow.

---

## 3D Surface Visualizations

### Himmelblau

![Himmelblau 3D surface](images/himmelblau_3d.png)

Two algorithms descend into different minima: Adam (red) drops into the (-2.81, 3.13) basin, while Momentum (green) finds (3, 2). The four deep wells are clearly visible on the surface.

### Ackley

![Ackley 3D surface](images/ackley_3d.png)

The flat plateau and sharp central needle are unmistakable in 3D. Adam's trajectory stays high on the outer shelf, unable to roll down into the deep central minimum.

---

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from src.algorithms import Adam, GradientDescent, MomentumGD
from src.functions import Rosenbrock
from src.runner import Runner

runner = Runner(func=Rosenbrock(), x0=[-1.5, 1.5], max_iter=300)
runner.add("GD", GradientDescent, lr=0.001)
runner.add("Momentum", MomentumGD, lr=0.001, momentum=0.9)
runner.add("Adam", Adam, lr=0.05)

runner.run()

# Static plots
runner.plot_contour(save_path="images/contour.png")
runner.plot_convergence(save_path="images/convergence.png")
runner.plot_combined(save_path="images/combined.png")

# Animations (GIF)
runner.animate_contour(save_path="images/contour.gif")
runner.animate_surface(save_path="images/surface.gif")
runner.animate_combined(save_path="images/combined.gif")
```

## Examples

```bash
python examples/compare_gradient_methods.py    # GD vs Momentum vs Adam
python examples/compare_all_on_rosenbrock.py   # All 5 algorithms head-to-head
python examples/single_algorithm_demo.py       # Adam across all 4 functions
python examples/surface_3d_demo.py             # 3D surface plots
python examples/combined_view_demo.py          # 3-panel showcase view
```

## Running Tests

```bash
pytest tests/ -v
```

## Project Structure

```
optimization-viz/
├── src/
│   ├── algorithms/      # GD, Momentum, Adam, SA, PSO (step generator pattern)
│   ├── functions/       # Rosenbrock, Rastrigin, Himmelblau, Ackley
│   ├── visualizer/      # Contour, surface, convergence, and combined views
│   └── runner.py        # High-level API: add algorithms, run, visualize
├── examples/            # Ready-to-run demo scripts
├── images/              # Generated plots (referenced in this README)
└── tests/               # Unit and integration tests (53 tests)
```
