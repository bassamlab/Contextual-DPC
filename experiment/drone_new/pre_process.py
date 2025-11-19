from experiment.base_experiment import BaseDroneExperiment

class pre_process(BaseDroneExperiment):
    name = "pre_process"


    def run(self) -> None:
        self.setup_data_and_planner()

