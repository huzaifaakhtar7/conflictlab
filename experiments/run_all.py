"""
Run every experiment in order (about 15 minutes on a laptop CPU).
    python experiments/run_all.py           # full
    python experiments/run_all.py --quick   # small smoke test of the referee part
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
quick = "--quick" in sys.argv
steps = ["exp1_toys.py", "exp2_multitask.py", "exp3_pinn.py",
         "exp4_referee.py" + (" --quick" if quick else "")]
for s in steps:
    t = time.time()
    print(f"\n===== {s} =====", flush=True)
    subprocess.run([sys.executable, *s.split()], cwd=HERE, check=True)
    print(f"===== {s} done in {time.time() - t:.0f}s =====", flush=True)
