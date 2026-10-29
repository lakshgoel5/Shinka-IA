import numpy as np
from multiprocessing import Pool
def _f(i): return i*i
def heilbronn_triangle11():
    with Pool(2) as p:
        p.map(_f, range(4))
    return np.zeros((11,2))
