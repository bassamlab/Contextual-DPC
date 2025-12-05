# Trajectory-Following Controllers for Autonomous Vehicles

This repository contains research code for data-driven trajectory-following controllers in simulation. It is designed to support reproducible experiments, easy onboarding for new students, and modular integration with simulation environments like [F1TENTH Gym](https://github.com/f1tenth/f1tenth_gym).

##  Running Experiments

For running your first DPC experiment, first you need to retrieve data.
This can be done by running the CollectData experiment, an easy way to do so is using the following command:
```bash
 python -m experiment.main +experiment=collect_data
```
The above configuration will:
- Run an experiment for 50 seconds 
- Create column names for data
- Set default data collection setting

After this you will have a run in the folder:
```
├── outputs
    ├──single
        ├── yyyy-mm-dd-HH-MM-SS_+experiment=collect_data
```
If the run has acceptable performance, one can move it to the data folder. (defined by experiment.data_dir) 
It is recommended to rename it from the original name such that the type of data collection performed is more clear.
```
├── data
    ├── drone
        ├── your_run 
```

Then if you have your first data you can run your first DPC experiment by calling the following command:
```bash
python -m experiments.main
```

This will run an experiment that are currently defined by the config. 
To make your own experiments you can change these config settings! 
Later in the README, how to use hydra and create advanced experiments will be discussed.

## 📁 Project Structure
First lets get you an outline of what this project contains, and 
```
trajectory-following-framework/
├── controllers/            # Controller implementations (e.g., MPC, learned controllers)
    ├── base/               # Base DPC controllers
    ├── data_processing/    # Data operations module, loading and preprocessing 
        ├── filtering/      # Data filtering module
    ├── data_sampling/      # Offline and online data sampling for DPC
    ├── drone_dpc/          # Module implementing base controller and dpc for drone model
    ├── drone_mpc/          # Implementation MPC drone model
    ├── online/             # To be implemented online controller 
    ├── vehicle/            # Implementation vehicle controller
├── data/                   # Collected input-output data (generated during runs)
├── evaluation/             # visualization functions for multiruns
├── experiment/             # Experiment scripts and configurations
    ├── config/             # Hydra configuration
    ├── drone/              # Drone experiments
    ├── vehicle/            # Vehicle experiments (not implemented) 
    ├── base_drone_experiment.py    # Shared drone experiment script
    ├── main.py             # Hydra run file fore experiments
├── scenarios/              # Scenario definitions (e.g., track layouts)
├── test/                   # Pytest environment 
├── utils/                  # Various supporting scripts and modules
    ├── paths/              # Module for creating paths
    ├── config_logger.py    # Configuration for creating custom logger output
├── README.md               # This file
├── requirements.txt        # List of Python dependencies
```

## Hydra run configuration


### Single run

### Record data


### Multirun 

### Logging 
This module has very extensive logging 
## Modules

### Experiment


### Evaluation

### Scenarios
Module contains 


---

## 📦 Managing Dependencies

Notable dependencies include:

* `f1tenth_gym` (installed via pip from GitHub)
* `dtaidistance` (for trajectory comparison using DTW)

---

## 📜 License

This project is licensed under the MIT License. See [LICENSE](./LICENSE) for details.
