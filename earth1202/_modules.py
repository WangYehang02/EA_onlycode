from pathlib import Path
import importlib
import sys
from .settings import RUNTIME_MODULES

SOURCE = Path(__file__).resolve().parent / '_source'


def activate():
    directories = list(dict.fromkeys(str((SOURCE / p).parent) for p in RUNTIME_MODULES.values()))
    for name, relative in RUNTIME_MODULES.items():
        module = sys.modules.get(name)
        if module is not None:
            actual = getattr(module, '__file__', None)
            if actual is None or Path(actual).resolve() != (SOURCE / relative).resolve():
                raise RuntimeError('Module name already in use: ' + name)
    for directory in reversed(directories):
        if directory not in sys.path:
            sys.path.insert(0, directory)


def module(name):
    activate()
    return importlib.import_module(name)
