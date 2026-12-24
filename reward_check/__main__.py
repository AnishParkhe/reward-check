"""`python -m reward_check`, for when the console script is not on PATH."""
import sys

from .cli import entry

if __name__ == "__main__":
    sys.exit(entry())
