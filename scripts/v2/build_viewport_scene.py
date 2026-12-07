"""Generate the saved Play/Stop scene for the Isaac Sim viewport."""

from pathlib import Path
import argparse
import sys

default_scene = Path(__file__).resolve().parents[2] / "scene" / "WaterPouring_v2.usda"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=default_scene)
args, kit_args = parser.parse_known_args()
sys.argv[:] = [sys.argv[0], *kit_args]

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "multi_gpu": False})


def build(path):
    from pxr import Gf, Sdf, Usd, UsdGeom

    from water_piper import mount
    from water_scene import WATER, author, bind, material

    path = path.resolve()
    path.parent.mkdir(exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    author(stage, driven_fixture=False)
    mount(stage, path.parent)

    overview = UsdGeom.Camera.Define(stage, "/World/Overview")
    overview.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(-0.52, -0.82, 0.48), Gf.Vec3d(-0.16, 0.04, 0.105), Gf.Vec3d(0, 0, 1)
    ).GetInverse())
    overview.CreateFocalLengthAttr(26)
    overview.CreateClippingRangeAttr(Gf.Vec2f(0.02, 10))

    stand = material(stage, "TableLegs", (0.15, 0.17, 0.20))
    floor = material(stage, "Floor", (0.32, 0.34, 0.36))
    for name, x, y in (("FrontLeft", -0.31, -0.25), ("FrontRight", 0.36, -0.25),
                         ("BackLeft", -0.31, 0.25), ("BackRight", 0.36, 0.25)):
        leg = UsdGeom.Cube.Define(stage, "/World/TableLegs/" + name)
        leg.CreateSizeAttr(1)
        leg.AddTranslateOp().Set(Gf.Vec3d(x, y, -0.375))
        leg.AddScaleOp().Set(Gf.Vec3f(0.048, 0.048, 0.65))
        bind(leg.GetPrim(), stand)
    ground = UsdGeom.Cube.Define(stage, "/World/StudioFloor")
    ground.CreateSizeAttr(1)
    ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.72))
    ground.AddScaleOp().Set(Gf.Vec3f(12, 12, 0.04))
    bind(ground.GetPrim(), floor)

    behavior = stage.DefinePrim("/World/WaterPouringBehavior", "Xform")
    behavior.AddAppliedSchema("OmniScriptingAPI")
    behavior.CreateAttribute("omni:scripting:scripts", Sdf.ValueTypeNames.AssetArray, custom=False).Set(
        Sdf.AssetPathArray([Sdf.AssetPath("../scripts/v2/play_behavior.py")])
    )
    stage.GetRootLayer().Save()
    print(f"WATER_POURING_SCENE {path} particles={len(stage.GetPrimAtPath(WATER).GetAttribute('points').Get())}",
          flush=True)


try:
    build(args.output)
finally:
    app.close()
