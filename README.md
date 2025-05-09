# Trajectory-Following Controllers for Autonomous Vehicles

This repository contains research code for data-driven trajectory-following controllers in simulation. It is designed to support reproducible experiments, easy onboarding for new students, and modular integration with simulation environments like [F1TENTH Gym](https://github.com/f1tenth/f1tenth_gym).

---

## 📁 Project Structure

```
trajectory-following-framework/
├── controllers/        # Controller implementations (e.g., MPC, learned controllers)
├── experiments/        # Experiment scripts and configurations
├── scenarios/          # Scenario definitions (e.g., track layouts)
├── data/               # Collected input-output data (generated during runs)
├── notebooks/          # Optional: Jupyter notebooks for analysis
├── requirements.txt    # List of Python dependencies
├── README.md           # This file
```

---

## ⚙️ Setup Instructions

### 1. Clone the repository

```bash
git clone https://your.repo.url.git
cd trajectory-following-framework
```

### 2. Create a virtual environment (named `.venv-research`)

```bash
python3 -m venv .venv-research
```

### 3. Activate the virtual environment

* **macOS/Linux**:

  ```bash
  source .venv-research/bin/activate
  ```

* **Windows**:

  ```bash
  .venv-research\Scripts\activate
  ```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

Note: This will install all required packages, including `f1tenth_gym` directly from GitHub using pip. It is **not included as a submodule**, so there's no need to initialize submodules.

---

## 💻 IDE Integration

### ✅ PyCharm (Professional)

1. Open the project folder.
2. Go to **File → Settings → Project → Python Interpreter**.
3. Click the ⚙️ icon → "Add…" → **Existing Environment**.
4. Choose `.venv-research/bin/python` and confirm.

### ✅ VS Code

1. Open the project folder in VS Code.
2. Activate the environment in the terminal:

   ```bash
   source .venv-research/bin/activate     # macOS/Linux
   .venv-research\Scripts\activate        # Windows
   ```
3. Press `Ctrl+Shift+P` → "Python: Select Interpreter" → Choose `.venv-research/bin/python`.
4. (Optional) Add this to `.vscode/settings.json`:

   ```json
   {
     "python.defaultInterpreterPath": ".venv-research/bin/python"
   }
   ```

---

## 🧪 Running Experiments

From the project root, use:

```bash
python -m experiments.deepc
```

This ensures Python finds the correct project modules like `controllers` or `scenarios`.

All data is saved to:

```
{project-root}/data/paper/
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
