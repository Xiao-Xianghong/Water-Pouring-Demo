"""Run one Isaac Sim fixture trial and retain frame and physics evidence."""

import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("trial", choices=("dry", "cup", "pour"))
parser.add_argument("--fill", type=float, default=0.90, help="Initial fraction for the cup trial")
parser.add_argument("--angle", type=float, default=100, help="Maximum fixture tilt in degrees")
parser.add_argument("--hold", type=float, default=2.0, help="Hold duration in seconds for the pour trial")
parser.add_argument("--vision-stop", action="store_true", help="Stop the fixture based on live RGB-D")
parser.add_argument("--beads", action="store_true", help="Use rigid beads in the pour trial")
parser.add_argument("--build-only", action="store_true", help="Save scene and exit before physics starts")
parser.add_argument("--gpu", type=int, default=0, help="Isaac renderer and PhysX GPU ordinal")
parser.add_argument("--output", type=Path, required=True)
args, kit_args = parser.parse_known_args()
if args.beads and args.trial != "pour":
    parser.error("--beads applies to the pour trial")

import sys
import traceback
sys.argv[:] = [sys.argv[0], *kit_args]
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False})


def main():
    import json
    import math
    from dataclasses import asdict
    from types import SimpleNamespace

    import carb
    import numpy as np
    import omni.usd
    from PIL import Image
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, RigidPrim

    from water_control import PourStop
    from water_evaluation import FluidEvaluation
    from water_perception import TaskCamera
    from water_scene import BOTTLE, CUP_FLOOR, CUP_ML, CUP_RADIUS, CUP_RIM, FIXED, HZ, PHYSICS, WATER_ML, author
    from water_vision import CupLevel

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    liquid_ml = {"dry": 0, "cup": args.fill * CUP_ML, "pour": WATER_ML}[args.trial]
    count = author(stage, "cup" if args.trial == "cup" else "bottle", liquid_ml, beads=args.beads)
    stage.GetRootLayer().Export(str(output / "scene.usda"))
    print(f"SCENE {output / 'scene.usda'} particles={count}", flush=True)
    if args.build_only:
        return

    settings = carb.settings.get_settings()
    settings.set_bool("/physics/updateToUsd", True)
    settings.set_bool("/physics/updateParticlesToUsd", True)
    settings.set_bool("/physics/updateToFabric", False)
    settings.set_bool("/physics/updateParticlesToFabric", False)

    world = World(physics_dt=1 / HZ, rendering_dt=0.0, stage_units_in_meters=1.0,
                  physics_prim_path=PHYSICS)
    physics = world.get_physics_context()
    physics.enable_gpu_dynamics(True)
    physics.set_broadphase_type("GPU")
    physics.enable_fabric(False)
    world.reset()
    camera = None
    liquid = None
    if args.trial != "dry":
        camera = TaskCamera(stage)
        # This fixture uses authored dimensions as references when validating the sensor.
        cup = SimpleNamespace(cup_rim=np.array([.020, 0, CUP_RIM]),
                              cup_base=np.array([.020, 0, CUP_FLOOR]), cup_radius=CUP_RADIUS)
        liquid = CupLevel(cup, camera.intrinsics, camera.world_from_optical, (480, 640))
    arm = Articulation(FIXED, reset_xform_properties=False)
    arm.initialize()
    bottle = RigidPrim(BOTTLE, reset_xform_properties=False)
    bottle.initialize()
    print(f"PHYSICS fixture_links={arm.body_names} joints={arm.dof_names}", flush=True)
    evaluation = FluidEvaluation(stage, bottle, liquid_ml, count) if count else None

    tilt = arm.get_dof_index("Tilt")
    settle = 1.0
    ramp = args.angle / 65
    return_start = settle + ramp + args.hold
    if args.trial == "dry":
        return_start = settle + ramp + 1.0
    if args.trial == "cup":
        return_start = settle
    trigger = return_start
    trigger_angle = args.angle
    stop_reason = "fixture hold elapsed"
    samples = []
    stop = PourStop()
    for tick in range(round((return_start + ramp + 1.6) * HZ)):
        now = tick / HZ
        target = min(args.angle, max(0.0, 65 * (now - settle)))
        if now >= trigger:
            target = max(0.0, trigger_angle - 95 * (now - trigger))
        if args.trial == "cup":
            target = 0.0
        arm.set_joint_position_targets(np.array([[math.radians(target)]]), joint_indices=[tilt])
        world.step(render=camera is not None and tick % (HZ // 20) == 0)
        if tick % (HZ // 20) != 0:
            continue

        joint_load = np.asarray(arm.get_measured_joint_forces(joint_names=["Tilt"]))[0, 0]
        sample = {
            "t": now, "target_deg": target,
            "tilt_deg": math.degrees(float(np.asarray(arm.get_joint_positions())[0, tilt])),
            "fixture_wrench": joint_load.tolist(),
        }
        if camera is not None and camera.capture():
            rgb, depth = camera.last_frame
            level = liquid.read(depth)
            if level is not None:
                sample["vision"] = asdict(level)
            if tick % (HZ // 2) == 0:
                Image.fromarray(rgb[..., :3]).save(output / f"rgb-{tick:04}.png")
            if (args.vision_stop and args.trial == "pour" and now < trigger
                    and level is not None and stop.update(now, level.fraction)):
                trigger, trigger_angle = now, target
                stop_reason = "RGB-D fill forecast"
        if evaluation is not None:
            sample.update(evaluation.sample())
        samples.append(sample)
        if tick % (HZ // 2) == 0:
            print("SAMPLE", sample, flush=True)
    if camera is not None:
        camera.close()
    world.stop()
    result = {"trial": args.trial, "liquid_ml": liquid_ml, "cup_capacity_ml": CUP_ML,
              "stop_reason": stop_reason, "return_started_s": trigger, "samples": samples}
    if args.trial == "pour":
        result["final_cup_fraction"] = float(np.median([x["cup_fraction"] for x in samples[-10:]]))
        result["pass"] = 0.85 <= result["final_cup_fraction"] < 0.95
    (output / "trial.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"RESULT {output / 'trial.json'} {result.get('final_cup_fraction', '')}", flush=True)


try:
    main()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
