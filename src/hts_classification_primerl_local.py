import importlib.util
import sys
from pathlib import Path


_LOADER_MODULE_NAME = "_prime_rl_hts_classification_primerl_loader"
_LOADER_PATH = Path(__file__).with_name("hts_classification_primerl.py")


def _load_local_loader():
    module = sys.modules.get(_LOADER_MODULE_NAME)
    if module is not None:
        return module

    spec = importlib.util.spec_from_file_location(_LOADER_MODULE_NAME, _LOADER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load HTS env loader from {_LOADER_PATH}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[_LOADER_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


load_environment = _load_local_loader().load_environment

__all__ = ["load_environment"]
