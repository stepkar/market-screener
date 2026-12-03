"""Market trend direction and reversal screening."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ms-trend")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = ["__version__"]
