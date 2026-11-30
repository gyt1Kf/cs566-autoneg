import cv2
import numpy as np
from skimage.segmentation import slic

DEFAULT_THRESHOLD = 22
DEFAULT_MIN_AREA = 300
# Cap merges in preview pixels so a reference stays local to the clicked area.
DEFAULT_MAX_AREA = 24000


class RegionGraph:
    def __init__(self, rgb):
        h, w = rgb.shape[:2]
        self.tiles = slic(rgb, n_segments=max(1, h*w//64), compactness=9,
                          sigma=0.8, start_label=0)
        ids = self.tiles.ravel()
        self.sizes = np.bincount(ids)
        lab = cv2.cvtColor(rgb.astype(np.float32)/255, cv2.COLOR_RGB2LAB)
        means = np.column_stack([np.bincount(ids, weights=channel.ravel())
                                 for channel in lab.transpose(2, 0, 1)])
        self.color_sums = means.copy()
        means /= np.maximum(1, self.sizes[:, None])

        # Record each touching pair once and visit the closest colors first.
        pairs = []
        for grid in (self.tiles, self.tiles.T):
            left, right = grid[:, :-1], grid[:, 1:]
            border = left != right
            pairs.append(np.column_stack((left[border], right[border])))
        edges = np.unique(np.sort(np.concatenate(pairs), axis=1), axis=0)
        distances = np.linalg.norm(means[edges[:, 0]] - means[edges[:, 1]], axis=1)
        self.edges = [(float(distances[i]), int(edges[i, 0]), int(edges[i, 1]))
                      for i in distances.argsort(kind="stable")]

    def labels(self, threshold=DEFAULT_THRESHOLD, min_area=DEFAULT_MIN_AREA, max_area=DEFAULT_MAX_AREA):
        if threshold < 0 or min_area < 1 or max_area < min_area:
            raise ValueError("Invalid threshold or area limits.")
        
        parent = list(range(len(self.sizes)))
        size = self.sizes.tolist()
        totals = self.color_sums.copy()

        def root(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def join(a, b):
            if size[a] + size[b] > max_area:
                return
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
            totals[a] += totals[b]

        for _, a, b in self.edges:
            a, b = root(a), root(b)
            if a == b or min(size[a], size[b]) >= min_area:
                continue
            # Avoid merging regions with very different colors.
            color_a = totals[a] / size[a]
            color_b = totals[b] / size[b]

            # Compare the growing regions as well to avoid chaining across gradients.
            if np.linalg.norm(color_a - color_b) <= threshold * 1.5:
                join(a, b)
        for _, a, b in self.edges:
            a, b = root(a), root(b)
            if a != b and min(size[a], size[b]) < min_area:
                join(a, b)
        return np.array([root(i) for i in range(len(parent))], dtype=np.int32)[self.tiles]
