from experiment.base_drone_experiment import BaseDroneExperiment

class PreProcess(BaseDroneExperiment):
    name = "pre_process"


    def run(self) -> None:
        self.setup_data_and_planner()

