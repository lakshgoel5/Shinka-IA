"""Launcher: install ahd_patches, then run the normal SkyDiscover CLI in-process.

  python run_ahd.py optimize <initial_program> <evaluator> --config c.yaml --output out ...
(same arguments as `skydiscover optimize`; behaviour switches via AHD_* env vars, see ahd_patches.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ahd_patches  # noqa: E402

if __name__ == "__main__":
    ahd_patches.install()
    from skydiscover.optimize.cli import main
    sys.exit(main(sys.argv[2:] if sys.argv[1:2] == ["optimize"] else sys.argv[1:]))
