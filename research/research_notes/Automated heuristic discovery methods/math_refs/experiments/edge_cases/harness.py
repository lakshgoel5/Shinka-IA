import os, sys, importlib.util, time
sys.dont_write_bytecode=True
sys.path.insert(0, os.environ.get("EVALKIT_DIR", "starter_kit/col8385_project/problems"))  # dir containing evalkit.py (read-only use)
import evalkit
def run(progfile, limit, grace):
    def one():
        import random, numpy as np
        random.seed(0); np.random.seed(0)
        prog=evalkit.load_program(progfile)
        t0=time.perf_counter(); out=prog.heilbronn_triangle11(); dt=time.perf_counter()-t0
        return {"score":1.0,"program_time":dt}
    return evalkit.run_instance(one, (), limit, grace)
if __name__=="__main__":
    for name,limit,grace in [("prog_thread.py",3,2),("prog_pool.py",3,2),("prog_executor.py",3,2),("prog_sleep.py",3,1),("prog_sleep.py",3,10),("prog_sleep.py",8,1),("prog_os_exit.py",3,1),("prog_big_alloc.py",3,1),("prog_rand.py",3,1),("prog_rand.py",3,1)]:
        t=time.time(); r=run(name,limit,grace); print(f"{name:18s} limit={limit} grace={grace}: {r['status']:8s} score={r['score']} program_time={r['program_time']} wall={time.time()-t:.1f}s err={str(r['error'])[:110]}")
