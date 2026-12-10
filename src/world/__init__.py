from pathlib import Path

WORLD_PATH = Path(__file__).resolve().parent
WORLD_PATH = str(WORLD_PATH)

__all__ = [
    "WORLD_PATH"
]