# graph/distance_weighted.py
"""
Minimal AdjMatrixGraph placeholder to satisfy import in Model.
This implementation intentionally sets A_binary = None so the
unit_gcn_dynamic will treat it as "no static adjacency" and
use dynamic adjacency (computed at runtime) instead.

If you prefer a static adjacency, extend this class to compute a
(V,V) numpy array and set self.A_binary accordingly.
"""

class AdjMatrixGraph:
    def __init__(self, labeling_mode=None, **kwargs):
        # keep labeling_mode for API compatibility
        self.labeling_mode = labeling_mode
        # No static adjacency; dynamic adjacency module will compute A at runtime.
        self.A_binary = None

    def __repr__(self):
        return f"AdjMatrixGraph(labeling_mode={self.labeling_mode})"
