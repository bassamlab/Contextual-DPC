# Subpackage initializer for data_processing.filtering
# Export the public filter_similar_paths entrypoint.

from .core import filter_similar_paths

__all__ = ["filter_similar_paths"]