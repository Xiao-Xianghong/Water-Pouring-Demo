"""Show the camera observations and the decisions already used by the policy."""

import numpy as np
import omni.ui as ui
from water_scene import DEFAULT_CUP
from v3_receiver import PetBottle
from PIL import Image, ImageDraw


class WaterDebugWindow:
    def __init__(self, cup, bottle_ml, apply_dimensions):
        self.window = ui.Window("Water Pouring Vision  |  v3", width=620, height=900, visible=True)
        self.window.frame.raster_policy = ui.RasterPolicy.NEVER
        self.pickup_image = ui.ByteImageProvider()
        self.cup_image = ui.ByteImageProvider()
        pet = isinstance(cup, PetBottle)
        settings = DEFAULT_CUP if pet else cup
        self.height = ui.SimpleFloatModel(settings.height * 1000)
        self.radius = ui.SimpleFloatModel(settings.radius * 1000)
        self.bottle_ml = bottle_ml
        self.apply_dimensions = apply_dimensions

        with self.window.frame:
            with ui.VStack(spacing=5, style={"margin": 8}):
                with ui.HStack(height=26, spacing=7):
                    ui.Label("Receiver", width=95)
                    self.selector = ui.ComboBox(int(pet), "Opaque cup", "Clear PET water bottle (200 mL)")
                    self.apply_button = ui.Button("Apply", width=75, clicked_fn=self._apply_settings)
                with ui.HStack(height=26, spacing=7):
                    ui.Label("Cup height (mm)", width=118)
                    self.height_field = ui.FloatField(self.height, width=68, precision=1, step=1)
                    ui.Label("Inner radius (mm)", width=126)
                    self.radius_field = ui.FloatField(self.radius, width=68, precision=1, step=1)

                self.volumes = ui.Label("", height=22)
                self.pickup_panel = self._panel("Pickup RGB-D", self.pickup_image)
                self.cup_panel = self._panel("Liquid surface from the same RGB-D camera", self.cup_image)
                self.status = ui.Label("", height=24)
                self.level_status = ui.Label("", height=24)
                self.decision_status = ui.Label("", height=24)
        self.selector.model.add_item_changed_fn(lambda *_: self.set_dimensions_editable(True))
        self.set_dimensions_editable(True)
        self.start("Select receiver and Apply while stopped")
        self.show_volumes(cup)

    def _apply_settings(self):
        try:
            dimensions = self.apply_dimensions(
                self.height.as_float / 1000, self.radius.as_float / 1000, self.pet_selected()
            )
        except ValueError as error:
            self.status.text = str(error)
            return
        self.show_volumes(dimensions)

    def show_volumes(self, cup):
        name = "PET  8.5 g" if isinstance(cup, PetBottle) else "Cup"
        self.volumes.text = (
            f"{name} capacity  {cup.capacity_ml:.1f} mL    |    Bottle initial fill  {self.bottle_ml:.1f} mL"
        )

    def pet_selected(self):
        return self.selector.model.get_item_value_model().as_int == 1

    def set_dimensions_editable(self, editable):
        self.selector.enabled = editable
        self.height_field.enabled = self.radius_field.enabled = editable and not self.pet_selected()
        self.apply_button.enabled = editable

    @staticmethod
    def _panel(name, provider):
        with ui.VStack(spacing=3):
            ui.Label(name, height=22)
            return ui.ImageWithProvider(provider, fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)

    def start(self, message):
        self.pickup_panel.visible = False
        self.cup_panel.visible = False
        self.status.text = message
        self.level_status.text = ""
        self.decision_status.text = ""

    @staticmethod
    def _display(provider, widget, image):
        rgba = image.convert("RGBA")
        provider.set_data_array(np.asarray(rgba), list(rgba.size), strict=True)
        widget.visible = True

    def show_pickup(self, camera, observation, masks=None):
        if camera.last_frame is None:
            return
        rgb = camera.last_frame[0][..., :3].copy()
        if masks is not None:
            for name, color in (("bottle", (60, 240, 135)), ("cup", (255, 210, 50))):
                mask = masks[name]
                rgb[mask] = 0.7 * rgb[mask] + 0.3 * np.asarray(color)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        if observation is not None:
            optical_from_world = np.linalg.inv(camera.world_from_optical)

            def project(points):
                points = np.atleast_2d(points)
                xyz = points @ optical_from_world[:3, :3].T + optical_from_world[:3, 3]
                uv = xyz @ camera.intrinsics.T
                return [tuple(p) for p in uv[:, :2] / uv[:, 2:3]]

            base = observation.bottle_base
            axis = observation.bottle_axis
            bottom, center, top = project(base + np.array([[0], [0.5], [1]]) * observation.bottle_height * axis)
            draw.line([bottom, top], fill="#59ff94", width=4)
            u, v = center
            draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill="#59ff94", outline="black")
            draw.text(
                (u + 9, v),
                f"Midpoint, height {observation.bottle_height * 100:.1f} cm",
                fill="#59ff94",
                stroke_width=2,
                stroke_fill="black",
            )
            theta = np.linspace(0, 2 * np.pi, 49)
            ring = observation.cup_rim + observation.cup_radius * np.column_stack(
                (np.cos(theta), np.sin(theta), np.zeros_like(theta))
            )
            draw.line(project(ring), fill="#ffdb55", width=3)
            [(u, v)] = project(observation.cup_rim)
            draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill="#ffdb55", outline="black")
            cup_height_cm = (observation.cup_rim[2] - observation.cup_base[2]) * 100
            draw.text(
                (u + 9, v),
                f"Receiver height {cup_height_cm:.1f} cm",
                fill="#ffdb55",
                stroke_width=2,
                stroke_fill="black",
            )
        self._display(self.pickup_image, self.pickup_panel, image)

    def show_level(self, rgba, level, view):
        rgb = rgba[..., :3].copy()
        left, top, right, bottom = view.crop
        if level is None:
            self.level_status.text = "Liquid level unavailable"
        else:
            crop = rgb[top:bottom, left:right]
            crop[view.mask] = 0.55 * crop[view.mask] + 0.45 * np.array([55, 245, 215])
            self.level_status.text = (
                f"Estimated fill  {level.fraction:.1%}  |  " f"{(level.surface_z - view.base_z) * 1000:.1f} mm"
            )
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        angles = np.linspace(0, 2 * np.pi, 49)
        circle = view.center + view.radius * np.column_stack((np.cos(angles), np.sin(angles)))
        rim = np.column_stack((circle, np.full(len(angles), view.rim_z)))
        draw.line([tuple(uv) for uv in view.project(rim)], fill="#ffdb55", width=2)
        margin = max(right - left, bottom - top) // 4
        image = image.crop(
            (
                max(0, left - margin),
                max(0, top - margin),
                min(image.width, right + margin),
                min(image.height, bottom + margin),
            )
        )
        self._display(self.cup_image, self.cup_panel, image)

    def show_decision(self, time, estimate, target, triggered):
        decision = f"   |   Return triggered at {time:.2f} s" if triggered else ""
        self.decision_status.text = f"Mean fill  {estimate:.1%}   |   Controller target  {target:.0%}{decision}"

    def destroy(self):
        self.window.destroy()
