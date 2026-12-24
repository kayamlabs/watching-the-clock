"""python -m horizon_check [agent] [seeds]: run the check on the toy stockroom with a scripted agent."""
import sys

from . import run
from .toy import AGENTS, ToyStockroom

name = sys.argv[1] if len(sys.argv) > 1 else "clock_watcher"
if name not in AGENTS:
    sys.exit(f"choose an agent from: {', '.join(AGENTS)}")
print(run(ToyStockroom, AGENTS[name], range(int(sys.argv[2]) if len(sys.argv) > 2 else 20), agent_name=f"scripted: {name}"))
