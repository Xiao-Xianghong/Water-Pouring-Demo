"""Grounding DINO boxes and SAM 2 masks for one RGB frame."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]


def segment(rgb, gpu, two_bottles=False):
    runtime = PROJECT / "envs/text_perception"
    env = os.environ.copy()
    for name in ("PYTHONHOME", "LD_LIBRARY_PATH"):
        env.pop(name, None)
    env["PYTHONPATH"] = str(runtime / "lib/python3.10/site-packages")
    # Keep the image and masks on files so Kit's subprocess stdio is only used
    # for text diagnostics, including when this runs in the WebRTC experience.
    with TemporaryDirectory(prefix="water-pouring-vision-") as folder:
        request = Path(folder) / "rgb.npy"
        response = Path(folder) / "masks.npz"
        log = Path(folder) / "worker.log"
        np.save(request, np.ascontiguousarray(rgb[..., :3]))
        command = [str(runtime / "bin/python"), str(Path(__file__).resolve()),
                   str(request), str(response), str(gpu), str(int(two_bottles))]
        try:
            with log.open("wb") as output:
                result = subprocess.run(command, env=env, stdin=subprocess.DEVNULL,
                                        stdout=output, stderr=subprocess.STDOUT, timeout=90)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("DINO/SAM localization timed out") from error
        messages = log.read_text(errors="replace").strip()
        if messages:
            print(messages, flush=True)
        if result.returncode or not response.is_file() or response.stat().st_size == 0:
            detail = messages.splitlines()[-1] if messages else "worker returned no masks"
            raise RuntimeError(f"DINO/SAM localization failed (exit {result.returncode}): {detail}")
        with np.load(response) as masks:
            return {name: masks[name] for name in masks.files}


def serve(request, response, gpu, two_bottles):
    import json

    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    sys.path.insert(0, str(PROJECT / "third_party/sam2"))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    torch.cuda.set_device(gpu)
    rgb = np.load(request)
    image = Image.fromarray(rgb)
    with torch.inference_mode():
        model_path = PROJECT / "models/grounding-dino-tiny"
        processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(model_path), local_files_only=True
        ).to("cuda").eval()
        predictor = SAM2ImagePredictor(build_sam2(
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            str(PROJECT / "models/sam2.1_hiera_tiny.pt"), device="cuda", apply_postprocessing=False,
        ))
        boxes = {}
        for name, text in (("bottle", "water bottle."), ("cup", "drinking cup.")):
            inputs = processor(images=image, text=text, return_tensors="pt").to("cuda")
            result = processor.post_process_grounded_object_detection(
                detector(**inputs), inputs.input_ids, box_threshold=.22, text_threshold=.19,
                target_sizes=[image.size[::-1]],
            )[0]
            proposals = [
                {"box": box.tolist(), "score": float(score), "label": label}
                for box, score, label in zip(
                    result["boxes"].cpu(), result["scores"].cpu(), result["labels"],
                )
            ]
            proposals.sort(key=lambda proposal: proposal["score"], reverse=True)
            print("TEXT_DETECTIONS " + json.dumps({"target": name, "text": text, "proposals": proposals}),
                  flush=True)
            if not proposals:
                raise RuntimeError(f"No text detection for {name}: {text}")
            if two_bottles:
                for proposal in proposals:
                    box = np.array(proposal["box"])
                    if "bottle" not in boxes:
                        boxes["bottle"] = box
                        continue
                    other = boxes["bottle"]
                    overlap = np.maximum(0, np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2]))
                    if overlap.prod() < .4 * min(np.prod(box[2:]-box[:2]), np.prod(other[2:]-other[:2])):
                        boxes["cup"] = box
                        break
                if "cup" not in boxes:
                    raise RuntimeError("Expected two separate water bottles")
                break
            box = np.array(proposals[0]["box"])
            box[0::2] = box[0::2].clip(0, image.width - 1)
            box[1::2] = box[1::2].clip(0, image.height - 1)
            boxes[name] = box
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(rgb)
            masks = {
                name: predictor.predict(box=box, multimask_output=False)[0][0] > 0
                for name, box in boxes.items()
            }
    np.savez_compressed(response, **masks)


if __name__ == "__main__":
    serve(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:] == ["1"])
