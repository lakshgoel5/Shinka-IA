import runpy, sys
sys.argv=['x']
ns = runpy.run_path("sim_meta_prompt.py")  # reuse helpers (prints its own table again; ignore)
