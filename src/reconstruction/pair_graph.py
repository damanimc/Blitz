"""Build undirected camera pairs from calibrated spatial distance."""

from itertools import combinations

import numpy as np


def camera_pairs(centers, neighbors, eligible=None):
    count = len(centers)
    if not neighbors or neighbors >= count-1:
        return [(a,b) for a,b in combinations(range(count),2) if eligible is None or eligible[a,b]]
    distances = np.linalg.norm(centers[:,None]-centers[None,:],axis=2)
    np.fill_diagonal(distances,np.inf)
    if eligible is not None:
        distances[~eligible] = np.inf
    nearest = np.argsort(distances,axis=1,kind="stable")[:,:neighbors]
    pairs = {tuple(sorted((i,int(j)))) for i, row in enumerate(nearest) for j in row if np.isfinite(distances[i,j])}
    return sorted(pairs)
