import numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
def _f(i): return i*i
def heilbronn_triangle11():
    with ThreadPoolExecutor(2) as ex: list(ex.map(_f, range(4)))
    with ProcessPoolExecutor(2) as ex: list(ex.map(_f, range(4)))
    return np.zeros((11,2))
