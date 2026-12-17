"""Run a PiPER grasp and visually controlled water-pouring episode."""

import argparse
from pathlib import Path
import secrets
import sys
import traceback

parser = argparse.ArgumentParser(description=__doc__)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v2"))
parser.add_argument("--receiver", choices=["cup", "bottle"], default="cup")
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--dry", action="store_true", help="Check PiPER trajectory and grasp with an empty bottle")
parser.add_argument("--beads", action="store_true", help="Use the granular simulation model")
parser.add_argument("--seed", type=int, help="Replay a specific random placement")
parser.add_argument("--cup-height-mm", type=float, help="Overall cup height in millimetres")
parser.add_argument("--cup-radius-mm", type=float, help="Inner cup radius in millimetres")
args, kit_args = parser.parse_known_args()
sys.argv[:] = [sys.argv[0], *kit_args]

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False})


def main():
    import json
    from dataclasses import asdict

    import carb
    import numpy as np
    import omni.usd
    from PIL import Image
    from scipy.spatial.transform import Rotation
    from isaacsim.core.api import World
    from isaacsim.core.prims import RigidPrim
    from pxr import Usd

    from v3_episode import FILL_STOP, run_motion
    from v3_evaluation import FluidEvaluation
    from water_layout import ScenePlacement, sample_layout
    from water_perception import TaskCamera
    from water_piper import Kinematics, PiperSimBridge, mount
    from water_scene import BOTTLE, DEFAULT_CUP, HZ, PHYSICS, WATER_ML, CupDimensions, author
    from water_segmentation import segment
    from v3_receiver import PetBottle, set_receiver
    from v3_vision import observe, level_sensor

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    stage_path = output / "scene.usda"
    context = omni.usd.get_context()
    cup = CupDimensions(
        DEFAULT_CUP.height if args.cup_height_mm is None else args.cup_height_mm / 1000,
        DEFAULT_CUP.radius if args.cup_radius_mm is None else args.cup_radius_mm / 1000,
    )
    bottle_ml = 0 if args.dry else WATER_ML
    # Author relative PiPER asset paths into the saved stage, where they resolve during composition.
    saved = Usd.Stage.CreateNew(str(stage_path))
    count = author(saved, driven_fixture=False, liquid_ml=bottle_ml, beads=args.beads, dimensions=cup)
    pet = args.receiver == "bottle"
    if pet:
        cup = PetBottle()
        set_receiver(saved, cup)
    mount(saved, stage_path.parent)
    seed = secrets.randbits(32) if args.seed is None else args.seed
    layout = sample_layout(seed, cup.radius)
    ScenePlacement(saved).apply(layout)
    print(f"WATER_LAYOUT seed={seed} {layout}", flush=True)
    result = {
        "receiver": args.receiver,
        "seed": seed,
        "layout": asdict(layout),
        "position_source": "pre-grasp RGB-D",
        "cup_dimensions_m": {"height": cup.height, "radius": cup.radius},
        "cup_capacity_ml": cup.capacity_ml,
        "bottle_initial_ml": bottle_ml,
        "water_model": "dry" if args.dry else ("rigid beads" if args.beads else "PBD fluid"),
        "samples": [],
    }
    if pet:
        result["receiver_mass_kg"] = cup.mass
    saved.GetRootLayer().Save()
    context.open_stage(str(stage_path))
    stage = context.get_stage()
    kinematics = Kinematics(stage)

    world = World(physics_dt=1 / HZ, rendering_dt=0.0, stage_units_in_meters=1.0, physics_prim_path=PHYSICS)
    physics = world.get_physics_context()
    physics.enable_gpu_dynamics(True)
    physics.set_broadphase_type("GPU")
    physics.enable_fabric(False)
    settings = carb.settings.get_settings()
    settings.set_bool("/physics/updateParticlesToUsd", True)
    world.reset()
    camera = TaskCamera(stage)
    liquid = None
    try:
        for _ in range(60):
            world.render()
            if camera.capture():
                break
        if camera.last_frame is None:
            raise RuntimeError("Pickup camera did not return RGB-D")
        rgb, depth = camera.last_frame
        Image.fromarray(rgb[..., :3]).save(output / "pickup-rgb.png")
        np.savez_compressed(
            output / "pickup-rgbd.npz",
            depth=depth,
            intrinsics=camera.intrinsics,
            world_from_optical=camera.world_from_optical,
        )
        masks = segment(rgb, args.gpu, pet)
        observation = observe(camera, masks, pet)
        if not args.dry:
            liquid = level_sensor(camera, observation, pet)
            result["cup_floor_visible"] = liquid.refine_empty(depth)
            result["observed_cup_height_m"] = liquid.rim_z - liquid.base_z
            print(
                f"WATER_CUP_HEIGHT metres={result['observed_cup_height_m']:.4f} "
                f"inner_floor={result['cup_floor_visible']}",
                flush=True,
            )
    except RuntimeError as error:
        result["error"] = str(error)
        (output / "episode.json").write_text(json.dumps(result, indent=2) + "\n")
        camera.close()
        raise
    print(f"WATER_PICKUP_OBS {observation}", flush=True)
    bridge = PiperSimBridge(world)
    bottle = RigidPrim(BOTTLE, reset_xform_properties=False)
    world.reset()
    bridge.initialize()
    bottle.initialize()
    evaluation = FluidEvaluation(stage, bottle, bottle_ml, count) if count else None
    samples = result["samples"]
    tick = 0

    def step(phase):
        nonlocal tick
        # Match viewport feedback at every pour command, including fast fills.
        frame = liquid is not None and (
            phase == "pour" or (phase in ("prepour", "return", "settled") and tick % 2 == 0)
        )
        for i in range(HZ // 20):
            world.step(render=frame and i == HZ // 20 - 1)
        data = {
            "t": tick / 20,
            "phase": phase,
            "jaw_width_m": bridge.gripper_width(),
            "tcp_m": bridge.tcp().tolist(),
        }
        level = None
        if frame and camera.capture():
            rgb, depth = camera.last_frame
            level = liquid.read(rgb if pet else depth)
            if level is not None:
                data["vision"] = asdict(level)
            if tick % 10 == 0:
                Image.fromarray(rgb[..., :3]).save(output / f"rgb-{tick:04}.png")
        if evaluation is not None:
            data.update(evaluation.sample())
        else:
            pos, orientation = (np.asarray(value)[0] for value in bottle.get_world_poses())
            data["bottle_position_m"] = pos.tolist()
            data["bottle_axis"] = Rotation.from_quat(orientation[[1, 2, 3, 0]]).apply([0, 0, 1]).tolist()
        samples.append(data)
        if tick % 10 == 0:
            print("PIPER_SAMPLE", data, flush=True)
        tick += 1
        return level

    result["pickup_observation"] = {
        key: np.asarray(value).tolist() for key, value in asdict(observation).items()
    }
    try:
        episode = run_motion(bridge, kinematics, observation, dry=args.dry)
        level = None
        try:
            while True:
                phase = episode.send(level)
                level = step(phase)
        except StopIteration as done:
            stop_reason = done.value
        result["stop_reason"] = stop_reason
        result["sdk_frames"] = bridge.frame_counts
        result["final_jaw_width_m"] = bridge.gripper_width()
        if evaluation is not None:
            result["final_cup_fraction"] = float(np.median([x["cup_fraction"] for x in samples[-10:]]))
            result["volume_pass"] = 0.85 <= result["final_cup_fraction"] < 0.95
            result["pass"] = result["volume_pass"] and stop_reason == FILL_STOP
    except RuntimeError as error:
        result["error"] = str(error)
        raise
    finally:
        (output / "episode.json").write_text(json.dumps(result, indent=2) + "\n")
        bridge.close()
        camera.close()
        world.stop()
    print(f"EPISODE {output / 'episode.json'} {result.get('final_cup_fraction', '')}", flush=True)


try:
    main()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
