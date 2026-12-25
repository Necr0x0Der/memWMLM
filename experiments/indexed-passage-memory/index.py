"""FAISS indexes over unit vectors. Indexing never learns semantic alignment."""
import time
import numpy as np
import faiss


def unit(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite matrix')
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError('Cannot index/query zero vectors')
    return np.ascontiguousarray(x / norm)


class SearchIndex:
    def __init__(self, keys, kind='hnsw', m=32, ef_construction=200, ef_search=64):
        if kind not in ('exact', 'hnsw') or min(m, ef_construction, ef_search) < 1:
            raise ValueError('Invalid index configuration')
        self.keys = unit(keys)
        if not len(self.keys):
            raise ValueError('Empty bank')
        start = time.perf_counter()
        if kind == 'exact':
            self.index = faiss.IndexFlatIP(self.keys.shape[1])
        else:
            self.index = faiss.IndexHNSWFlat(self.keys.shape[1], m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = ef_construction
            self.index.hnsw.efSearch = ef_search
        self.index.add(self.keys)
        self.build_seconds = time.perf_counter()-start

    def search(self, queries, k):
        if k < 1:
            raise ValueError('k must be positive')
        if hasattr(self.index, 'hnsw'):
            self.index.hnsw.efSearch = max(self.index.hnsw.efSearch, k)
        start = time.perf_counter()
        distances, indices = self.index.search(unit(queries), min(k, self.index.ntotal))
        return indices, distances, time.perf_counter()-start

    def save(self, path):
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path):
        self = cls.__new__(cls)
        self.index = faiss.read_index(str(path))
        self.build_seconds = 0.
        return self
