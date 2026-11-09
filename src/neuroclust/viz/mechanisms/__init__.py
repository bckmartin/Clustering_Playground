"""Step-by-step "how it works" figures for each method page of the report.

Every function returns a matplotlib figure drawn on a small 2-D toy view of the synthetic
data (``toy_data``), so all method pages explain their mechanism on the same points.
One module per method family; :mod:`.kmeans` is the template the others follow.
"""

from .common import toy_data
from .kmeans import kmeans_steps

__all__ = ["kmeans_steps", "toy_data"]
