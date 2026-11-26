# Trajectory-Following Controllers for Autonomous Vehicles and Quadrotors

This is the code for the ECC 2026 paper *Less is More: Contextual Sampling for Nonlinear Data-Driven Predictive Control* ([IEEE Xplore](https://ieeexplore.ieee.org/document/11625380), [project page](https://bassamlab.github.io/DeePC-Contextual-Sampling/)). The experiments run in [F1TENTH Gym](https://github.com/f1tenth/f1tenth_gym) and [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones). If you use this work, please cite:

```bibtex
@inproceedings{beerwerth2026less,
  title     = {Less is More: Contextual Sampling for Nonlinear Data-Driven Predictive Control},
  author    = {Beerwerth, Julius and Alrifaee, Bassam},
  booktitle = {2026 European Control Conference (ECC)},
  year      = {2026},
  url       = {https://ieeexplore.ieee.org/document/11625380}
}
```

---

## 📁 Project Structure

```
trajectory-following-framework/
├── controller/        # Controller implementations (e.g., MPC, learned controllers)
├── evaluation/        # Evaluation scripts
├── experiment/        # Experiment scripts
├── external/          # External repositories, e.g., Select-DPC
├── scenario/          # Scenario definitions (e.g., track layouts)
├── simulation/        # Simulation configs
├── util/              # Helper functions
├── data/              # Collected input-output data (generated during runs)
├── requirements.txt   # List of Python dependencies
├── README.md          # This file
```

---

## ⚙️ Setup Instructions

### 1. Clone the repository

```bash
git clone git@git.rwth-aachen.de:CPM/Project/julius/software/deepc.git
cd deepc
git submodule update --init --recursive
```

### 2. Create a virtual environment (named `.venv-research`)

```bash
python3 -m venv .venv-dpc
```

### 3. Activate the virtual environment

* **macOS/Linux**:

  ```bash
  source .venv-dpc/bin/activate
  ```

* **Windows**:

  ```bash
  .venv-dpc\Scripts\activate
  ```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🧪 Running Experiments

From the project root, use:

```bash
python -m experiment.vehicle.collect_data
```

to collect data for DPC. Then, run:
```bash
python -m evaluation.vehicle.run
```
to run a single dpc experiment or:
```bash
python -m evaluation.vehicle.eval
```
to run the evaluation and:
```bash
python -m evaluation.vehicle.plot_eval
```
to generate the result plots. Remember to update the filename of the results you want to plot in /evaluation/vehicle/plot_eval.python

All data is saved to:

```
{project-root}/data/
```

---

## 📦 Managing Dependencies

To add a package:

```bash
pip install <package-name>
pip freeze > requirements.txt
```

Commit the updated `requirements.txt` to version control.

Notable dependencies include:

* `f1tenth_gym` (installed via pip from GitHub)
* `dtaidistance` (for trajectory comparison using DTW)

---

## 📜 License

This project is licensed under the MIT License. See [LICENSE](./LICENSE) for details.
