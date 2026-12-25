"""A conditional graph correction fitted on residuals at visible positions."""
from dataclasses import dataclass

import numpy as np

from ..neighborhood import row_normalize


def routes(mapping, arm):
    """Build routes before reading any validation-gene counts."""
    if mapping is None or arm == "self":
        return None
    spatial = {"learned": .75 * (1. - mapping.mismatch), "fixed50": .5,
               "spatial": 1., "expression": 0., "expression_matched": 0.}[arm]
    graph = (spatial * mapping.spatial_graph
             + (1. - spatial) * mapping.profile_graph).tocsr()
    graph.setdiag(0.)
    graph.eliminate_zeros()
    return row_normalize(graph)


@dataclass
class VisibleLag:
    train_graph: object
    query_graph: object
    coverage: np.ndarray

    def update(self, errors, local_fit):
        """Estimate how much signal is left after the ordinary local correction.

        The fitted slope is bounded by a mixture of a pooled and a gene-level
        estimate. A held node has no effect on any response used for training.
        """
        observed = self.train_graph @ errors
        numerator = np.sum(observed * errors, axis=0)
        energy = np.sum(observed ** 2, axis=0)
        shared = np.clip(numerator.sum() / max(energy.sum(), 1.e-10), 0., 1.25)
        each = np.clip(numerator / np.maximum(energy, 1.e-10), 0., 1.25)
        cap = .5 * (shared + each)
        innovation = np.sum((cap * observed) * (errors - local_fit), axis=0)
        fraction = np.clip(innovation / np.maximum(energy * cap ** 2, 1.e-10), 0., 1.)
        return self.coverage * fraction * cap * (self.query_graph @ errors)


def visible_lag(routes_matrix, train, test):
    """Exclude all masked and buffer rows from the two response operators."""
    if routes_matrix is None:
        return None
    visible = routes_matrix[:, train]
    local = row_normalize(visible[train])
    query = visible[test]
    coverage = np.sqrt(np.clip(2. * query.sum(axis=1).A1, 0., 1.))
    return VisibleLag(local, row_normalize(query), coverage[:, None])
