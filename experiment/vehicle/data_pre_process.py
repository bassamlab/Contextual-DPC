from experiment.base_vehicle_experiment import BaseVehicleExperiment

class PreProcess(BaseVehicleExperiment):
    def run(self) -> None:
        self.setup_data_and_planner()

