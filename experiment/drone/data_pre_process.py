from experiment.base_drone_experiment import BaseDroneExperiment

class PreProcess(BaseDroneExperiment):
    def run(self) -> None:
        self.setup_data_and_planner()

