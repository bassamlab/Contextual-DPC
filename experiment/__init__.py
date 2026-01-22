'''
from .drone.closed_loop_prediction import ClosedLoopPrediction as DroneClosedLoopPrediction
from .drone.closed_loop_control import ClosedLoopControl as DroneClosedLoopControl
from .drone.collect_data import CollectData as DroneCollectData
from .drone.deepc_prediction_new import DeePCprediction as DroneDeePCPrediction
from .drone.mpc import MPC as DroneMPC
from .drone.data_pre_process import PreProcess as DronePreProcess
from .vehicle.test import VehicleTest
from .vehicle.data_pre_process import PreProcess as VehiclePreProcess
from experiment.vehicle.collect_data import VehicleCollectData
from experiment.vehicle.vehicle_dpc_eval import VehicleDPCEval


__al__ = ['ClosedLoopPrediction',
          'ClosedLoopControl',
          'CollectPEData',
          'DeePCprediction',
          'MPC',
          'PreProcess'
]


# Mapping used by the main runner to instantiate experiments by name.
# Keys are class names (strings), values are the class objects.
AVAILABLE_EXPERIMENTS = {
    "DroneClosedLoopPrediction": DroneClosedLoopPrediction,
    "DroneClosedLoopControl": DroneClosedLoopControl,
    "DroneCollectData": DroneCollectData,
    "DroneDeePCprediction": DroneDeePCPrediction,
    "DroneMPC": DroneMPC,
    "DronePreProcess": DronePreProcess,
    "VehicleTest": VehicleTest,
    "VehicleCollectData": VehicleCollectData,
    "VehiclePreProcess": VehiclePreProcess,
    "VehicleDPCEval": VehicleDPCEval,
}
'''