try:
    from ._version import __version__
except ImportError:  # not installed
    __version__ = "0.0.0"

__all__ = ["SteadyStateCSR3D", "__version__"]


def __getattr__(name):
    """Import the class when it is first used, because Numba and SciPy take a second to load"""
    if name == "SteadyStateCSR3D":
        from .steady_state import SteadyStateCSR3D

        return SteadyStateCSR3D
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *__all__})
