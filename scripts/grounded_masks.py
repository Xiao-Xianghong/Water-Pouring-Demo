"""Grounding DINO boxes and SAM 2 masks for one RGB frame."""

from io import BytesIO
from pathlib import Path
import sys

import numpy as np


def serve(gpu):
    from contextlib import redirect_stdout
    import json

    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project / "third_party/sam2"))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    torch.cuda.set_device(gpu)
    rgb = np.load(BytesIO(sys.stdin.buffer.read()))
    image = Image.fromarray(rgb)
    with redirect_stdout(sys.stderr), torch.inference_mode():
        model_path = project / "models/grounding-dino-tiny"
        processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(model_path), local_files_only=True
        ).to("cuda").eval()
        predictor = SAM2ImagePredictor(build_sam2(
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            str(project / "models/sam2.1_hiera_tiny.pt"), device="cuda", apply_postprocessing=False,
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
    output = BytesIO()
    np.savez_compressed(output, **masks)
    sys.stdout.buffer.write(output.getvalue())


if __name__ == "__main__":
    serve(int(sys.argv[1]))
