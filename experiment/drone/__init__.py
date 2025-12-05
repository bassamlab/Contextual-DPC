from .closed_loop_prediction import ClosedLoopPrediction
from .closed_loop_control import ClosedLoopControl
from .collect_data import CollectData
from .deepc_prediction_new import DeePCprediction
from .mpc import MPC
from .data_pre_process import PreProcess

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
    "ClosedLoopPrediction": ClosedLoopPrediction,
    "ClosedLoopControl": ClosedLoopControl,
    "CollectData": CollectData,
    "DeePCprediction": DeePCprediction,
    "MPC": MPC,
    "PreProcess": PreProcess,
}
