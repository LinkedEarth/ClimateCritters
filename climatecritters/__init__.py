from . import utils
from .model_critters import *          # all concrete models at cc.*
from .core import Forcing, Model, Output   # top-level abstractions
from .core import forcing as forcing   # builder namespace at cc.forcing.*
from .utils.sweep import Sweep, SweepSpec, extract_metrics   # top-level workflow object
# from .utils import *

# get the version
from importlib.metadata import version
__version__ = version('climatecritters')