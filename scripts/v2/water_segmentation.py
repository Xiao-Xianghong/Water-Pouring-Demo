"""Use the shared Grounding DINO and SAM 2 worker."""

from pathlib import Path
import sys


scripts = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, scripts)
try:
    from grounded_masks import segment
finally:
    sys.path.remove(scripts)
