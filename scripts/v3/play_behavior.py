"""Run the existing PiPER episode on the Isaac Sim timeline."""

import asyncio
import importlib
from pathlib import Path
import secrets
import sys

import carb
from omni.behavior.scripting.core import BehaviorScript
import omni.kit.app
import omni.physx
from omni.kit.viewport.utility import get_active_viewport
from pxr import Usd

scripts = str(Path(__file__).resolve().parent)
shared_scripts = str(Path(scripts).parent)
v2 = str(Path(shared_scripts) / "v2")
sys.path[:0] = [scripts, v2, shared_scripts]
try:
    # The WebRTC Kit process keeps Python imports when the saved USD is reopened.
    for name in (
        "water_scene",
        "water_piper",
        "v3_aim",
        "v3_episode",
        "water_vision",
        "water_perception",
        "water_layout",
        "v3_receiver",
        "v3_debug_window",
        "grounded_masks",
        "water_segmentation",
        "v3_vision",
    ):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    from v3_episode import CONTROL_HZ, run_motion
    from v3_debug_window import WaterDebugWindow
    from water_layout import ScenePlacement, sample_layout
    from water_perception import TaskCamera
    from water_piper import Kinematics, PiperSimBridge
    from water_scene import CupDimensions, cup_dimensions, initial_water_ml, CUP
    from water_segmentation import segment
    from v3_receiver import PetBottle, set_receiver
    from v3_vision import observe, level_sensor
finally:
    sys.path.remove(v2)
    sys.path.remove(scripts)
    sys.path.remove(shared_scripts)

OVERVIEW = "/World/Overview"


class WaterPouringBehavior(BehaviorScript):
    def on_init(self):
        self._task = None
        self._reset_task = None
        self._placement = ScenePlacement(self.stage)
        self._pet = self.stage.GetPrimAtPath(CUP + "/PET").IsValid()
        self._cup = PetBottle() if self._pet else cup_dimensions(self.stage)
        self._debug = WaterDebugWindow(self._cup, initial_water_ml(self.stage), self._apply_cup_dimensions)
        self._place_next()
        self._select_overview()
        print("WATER_POURING_READY", flush=True)

    def _place_next(self):
        self._seed = secrets.randbits(32)
        layout = sample_layout(self._seed, self._cup.radius)
        if self._pet:
            from pxr import Gf

            self.stage.GetPrimAtPath(CUP).GetAttribute("xformOp:orient").Set(Gf.Quatf(1))
        self._placement.apply(layout)
        print(f"WATER_LAYOUT seed={self._seed} {layout}", flush=True)
        self._debug.status.text = f"Press Play for layout {self._seed}"

    def _apply_cup_dimensions(self, height, radius, pet):
        if self._task is not None:
            raise ValueError("Stop the scene before changing the cup dimensions")
        cup = PetBottle() if pet else CupDimensions(height, radius)
        with Usd.EditContext(self.stage, self.stage.GetRootLayer()):
            set_receiver(self.stage, cup)
        self._pet = pet
        self._placement = ScenePlacement(self.stage)
        self._placement.apply(sample_layout(self._seed, cup.radius))
        self._cup = cup
        self._debug.start(f"Receiver updated   |   Press Play for layout {self._seed}")
        return cup

    def _select_overview(self):
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = OVERVIEW

    def on_play(self):
        if self._task is None:
            self._debug.window.visible = True
            self._debug.set_dimensions_editable(False)
            self._debug.start(f"Layout {self._seed}   |   Observing source and receiver")
            self._task = asyncio.ensure_future(self._run())

    def on_stop(self):
        self._cancel_motion()
        if self._reset_task is None or self._reset_task.done():
            self._reset_task = asyncio.ensure_future(self._reset_layout())

    async def _reset_layout(self):
        await omni.kit.app.get_app().next_update_async()
        if self._task is None:
            self._place_next()
            self._debug.set_dimensions_editable(True)

    def _cancel_motion(self):
        if getattr(self, "_task", None) is not None:
            self._task.cancel()
            self._task = None

    def on_destroy(self):
        self._cancel_motion()
        if self._reset_task is not None:
            self._reset_task.cancel()
        self._debug.destroy()

    async def _run(self):
        app = omni.kit.app.get_app()
        elapsed = 0.0
        stage = self.stage
        bridge = None
        camera = None
        episode = None

        def count_step(dt):
            nonlocal elapsed
            elapsed += dt

        subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(count_step)
        try:
            while elapsed < 0.04:
                await app.next_update_async()
            kinematics = Kinematics(stage)
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                camera = TaskCamera(stage)
            for _ in range(60):
                await app.next_update_async()
                if camera.capture():
                    break
            if camera.last_frame is None:
                raise RuntimeError("Pickup camera did not return RGB-D")
            self._debug.show_pickup(camera, None)
            gpu = carb.settings.get_settings().get_as_int("/renderer/activeGpu")
            self._debug.status.text = f"Layout {self._seed}   |   Segmenting source and receiver"
            masks = await asyncio.to_thread(segment, camera.last_frame[0], gpu, self._pet)
            observation = observe(camera, masks, self._pet)
            self._debug.show_pickup(camera, observation, masks)
            rgb, depth = camera.last_frame
            liquid = level_sensor(camera, observation, self._pet)
            floor_visible = liquid.refine_empty(depth)
            print(
                f"WATER_CUP_HEIGHT metres={liquid.rim_z - liquid.base_z:.4f} inner_floor={floor_visible}",
                flush=True,
            )
            await app.next_update_async()
            print(f"WATER_PICKUP_OBS {observation}", flush=True)
            bridge = PiperSimBridge()
            bridge.initialize()
            episode = run_motion(
                bridge, kinematics, observation, on_decision=self._debug.show_decision
            )
            level = None
            previous_phase = None
            while True:
                phase = episode.send(level)
                if phase != previous_phase:
                    print(f"WATER_POURING_PHASE {phase}", flush=True)
                    self._debug.status.text = f"Layout {self._seed}   |   {phase.replace('_', ' ')}"
                    previous_phase = phase
                deadline = elapsed + 1 / CONTROL_HZ
                while elapsed < deadline:
                    await app.next_update_async()
                level = None
                # Preserve the trigger frame before the source occludes the receiver.
                if phase in ("prepour", "pour") and camera.capture():
                    rgba, depth = camera.last_frame
                    level = liquid.read(rgba if self._pet else depth)
                    self._debug.show_level(rgba, level, liquid)
        except StopIteration as done:
            print(f"WATER_POURING_DONE {done.value}", flush=True)
            self._debug.status.text = f"Layout {self._seed}   |   {done.value}"
        except Exception as error:
            carb.log_error(f"[Water pouring] {error}")
            self._debug.status.text = f"Layout {self._seed}   |   {error}"
        finally:
            subscription = None
            if episode is not None:
                episode.close()
            if camera is not None:
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    camera.close()
            if bridge is not None:
                bridge.close()
