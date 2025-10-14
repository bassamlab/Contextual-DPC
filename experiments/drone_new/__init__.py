from .closed_loop_prediction import ClosedLoopPrediction
from .closed_loop_control import ClosedLoopControl
from .collect_persistingly_exciting_data import CollectPEData
from .deepc_prediction import DeePCprediction

__al__ = ['ClosedLoopPrediction',
          'ClosedLoopControl',
          'CollectPEData',
          'DeePCprediction',
]


# Mapping used by the main runner to instantiate experiments by name.
# Keys are class names (strings), values are the class objects.
AVAILABLE_EXPERIMENTS = {
    "ClosedLoopPrediction": ClosedLoopPrediction,
    "ClosedLoopControl": ClosedLoopControl,
    "CollectPEData": CollectPEData,
    "DeePCprediction": DeePCprediction,
}
