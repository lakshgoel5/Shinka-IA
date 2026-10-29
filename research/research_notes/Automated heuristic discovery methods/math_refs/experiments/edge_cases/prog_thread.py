import numpy as np, threading
def heilbronn_triangle11():
    out=[]
    t=threading.Thread(target=lambda: out.append(1)); t.start(); t.join()
    return np.zeros((11,2))
