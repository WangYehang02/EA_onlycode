__version__ = '0.1.0'


def __getattr__(name):
    if name == 'SourceFreePicker':
        from .picker import SourceFreePicker
        return SourceFreePicker
    raise AttributeError(name)
