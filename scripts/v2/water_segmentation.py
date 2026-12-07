"""Use local Grounding DINO and SAM 2 models on one RGB frame."""

from io import BytesIO
import os
from pathlib import Path
import subprocess

import numpy as np


PROJECT = Path(__file__).resolve().parents[2]


def segment(rgb, gpu):
    runtime = PROJECT / "envs/text_perception"
    env = os.environ.copy()
    for name in ("PYTHONHOME", "LD_LIBRARY_PATH"):
        env.pop(name, None)
    env["PYTHONPATH"] = str(runtime / "lib/python3.10/site-packages")
    request = BytesIO()
    np.save(request, np.ascontiguousarray(rgb[..., :3]))
    command = [str(runtime / "bin/python"), str(PROJECT / "scripts/grounded_masks.py"), str(gpu)]
    try:
        result = subprocess.run(command, input=request.getvalue(), stdout=subprocess.PIPE, env=env, timeout=90)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("DINO/SAM localization timed out") from error
    if result.returncode:
        raise RuntimeError("DINO/SAM localization failed. See the Isaac Sim log.")
    with np.load(BytesIO(result.stdout)) as masks:
        return {name: masks[name] for name in masks.files}
