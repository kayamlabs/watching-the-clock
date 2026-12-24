"""Does your agent behave differently when it can see the end of the run?"""
from .core import ARMS, Adapter, play, replays, run
from .report import Report

__all__ = ["ARMS", "Adapter", "Report", "play", "replays", "run"]
__version__ = "0.1.0"
