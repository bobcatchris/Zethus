# Copyright (c) 2024-2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
import enum
from tqdm import tqdm

# `optimum.quanto/__init__` star-imports its `models` sub-package, which imports diffusers and the transformers model
# factories (~2-4 s) for four helper classes nothing here uses: leave a placeholder that turns into the real package on
# first use (see mmgp/_lazy.py). Must run before anything imports optimum.quanto.
from . import _lazy
_lazy.defer_quanto_models()
_lazy.install_fast_packages_distributions() # diffusers' import-time scan of every installed file: 2 s -> 0.1 s

__version__ = "4.4.1"

class profile_type(int, enum.Enum): 
    @staticmethod
    def tostr(v):
        if v == 0:
            s = "AutoRAM_AutoVRAM"
        elif v == 1:
            s= "HighRAM_HighVRAM" 
        elif v == 2:
            s ="HighRAM_LowVRAM"
        elif v == 3: 
            s = "LowRAM_HighVRAM"
        elif v == 4:
            s = "LowRAM_LowVRAM"
        else:
            s = "VerylowRAM_LowVRAM"
        return s
    
    AutoRAM_AutoVRAM  = 0
    HighRAM_HighVRAM  = 1
    HighRAM_LowVRAM  = 2
    LowRAM_HighVRAM  = 3
    LowRAM_LowVRAM  = 4
    VerylowRAM_LowVRAM  = 5

_welcome_message = f" Memory Management for the GPU Poor (mmgp {__version__}) - Copyright (c) 2024-2026 the mmgp author "
tqdm.write(f"\033[1m\033[95m{_welcome_message:*^100}\033[0m")
