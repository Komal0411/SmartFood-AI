"""SmartFood AI - food recognition, freshness screening and recipe matching."""

from .pipeline import AnalyzeOptions, FoodAnalyzer
from .store import DataStore

__version__ = "1.0.0"
__all__ = ["AnalyzeOptions", "FoodAnalyzer", "DataStore", "__version__"]
