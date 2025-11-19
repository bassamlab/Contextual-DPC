from .closed_loop_prediction import ClosedLoopPrediction
from .closed_loop_control import ClosedLoopControl
from .collect_persistingly_exciting_data import CollectPEData
from .deepc_prediction_new import DeePCprediction
from .mpc import MPC
from .pre_process import pre_process

__al__ = ['ClosedLoopPrediction',
          'ClosedLoopControl',
          'CollectPEData',
          'DeePCprediction',
          'MPC',
          'pre_process'
]


# Mapping used by the main runner to instantiate experiments by name.
# Keys are class names (strings), values are the class objects.
AVAILABLE_EXPERIMENTS = {
    "ClosedLoopPrediction": ClosedLoopPrediction,
    "ClosedLoopControl": ClosedLoopControl,
    "CollectPEData": CollectPEData,
    "DeePCprediction": DeePCprediction,
    "MPC": MPC,
    "pre_process": pre_process,
}
