"""Main-thread GLFW keyboard input and a four-view MuJoCo display."""

from __future__ import annotations

import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from itertools import product
from math import cos, isfinite, radians, sin, tan
from queue import Empty, SimpleQueue
from textwrap import wrap
from threading import current_thread, main_thread
from time import monotonic_ns
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

import glfw
import mujoco
import numpy as np

from ..bodies.head_camera import OVERVIEW_GROUP
from ..recording import PendingRGB

if TYPE_CHECKING:
    from ..backends.sim.mujoco import MujocoBackend
    from ..body_safety import XArmSafetyConfig

# The native MuJoCo wheel does not provide Python type stubs.
mj = cast(Any, mujoco)
_KEYS = {
    getattr(glfw, f"KEY_{name}"): name
    for name in (*"WSADEQ", *"IKJLOU", *"RFYH", "P", "N", "ENTER", "ESCAPE")
}
_SHIFT_KEYS = (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT)
_VIEW_KEYS = {
    glfw.KEY_0: None,
    glfw.KEY_1: 0,
    glfw.KEY_2: 1,
    glfw.KEY_3: 2,
    glfw.KEY_4: 3,
}
_CONTROLS_JA = (
    "左腕　W/S前後　A/D左右　E/Q上下，ハンドR開/F閉",
    "右腕　I/K前後　J/L左右　O/U上下，ハンドY開/H閉",
    "Shift回転　P画像　N次試行　Enter再準備　Esc終了",
    "1-4拡大　0四面表示，俯瞰はドラッグ回転・ホイール拡大",
)
_CONTROLS = (
    "Left arm    W/S forward/back    A/D left/right    E/Q up/down    gripper R open/F close",
    "Right arm    I/K forward/back    J/L left/right    O/U up/down    gripper Y open/H close",
    "Hold Shift for torso x/y/z rotation    |    P save RGB    N next trial    Enter rearm    Esc finish",
    "1-4 enlarge    0 reset four views    |    Overview    Drag to orbit    Scroll to zoom at pointer",
)
_BACKGROUND = (0.055, 0.075, 0.09)
_HEADER = (0.12, 0.17, 0.20)
_OVERVIEW_SIZE = (16, 10)


_JAPANESE_FONTS = (
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
)


class _JapaneseOverlay:
    """Draw the static Japanese legend with pixels rasterized by Pillow."""

    def __init__(self) -> None:
        self._key = None
        self._raster = None
        self._font_object = None
        self._font_size = None

    @staticmethod
    def _font(size: int):
        from PIL import ImageFont

        for name in _JAPANESE_FONTS:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return None

    def _cached_font(self, size: int):
        if self._font_size != size:
            self._font_object = self._font(size)
            self._font_size = size
        return self._font_object

    def _make_raster(
        self, text: str, width: int, height: int, line: int
    ) -> tuple[np.ndarray, int, int] | None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return None
        font_size = max(12, round(line * 0.58))
        font = self._cached_font(font_size)
        if font is None:
            return None
        lines = text.splitlines()
        if not lines:
            return None
        probe = Image.new("RGB", (1, 1))
        measure = ImageDraw.Draw(probe)
        boxes = [measure.textbbox((0, 0), row, font=font) for row in lines]
        left = min(box[0] for box in boxes)
        right = max(box[2] for box in boxes)
        text_width = max(1, int(right - left))
        padding = 6
        image_width = min(width, text_width + 2 * padding)
        raster_height = line * len(lines)
        image_height = min(height, raster_height)
        if image_width < 1 or image_height < 1:
            return None
        background = tuple(round(channel * 255) for channel in _BACKGROUND)
        image = Image.new("RGB", (image_width, raster_height), background)
        draw = ImageDraw.Draw(image)
        for row, line_text in enumerate(lines):
            draw.text(
                (padding - left, row * line + max(0, (line - font_size) // 2 - 1)),
                line_text,
                font=font,
                fill=(235, 242, 245),
            )
        if image_height != raster_height:
            image = image.crop(
                (0, raster_height - image_height, image_width, raster_height)
            )
        top_down = np.asarray(image, dtype=np.uint8)
        pixels = np.ascontiguousarray(top_down[::-1])
        return pixels, image.width, image.height

    def _rasterize(
        self, text: str, width: int, height: int, line: int
    ) -> tuple[np.ndarray, int, int] | None:
        key = (text, width, height, line)
        if key != self._key:
            self._raster = self._make_raster(text, width, height, line)
            self._key = key
        return self._raster

    def draw(self, text: str, width: int, height: int, line: int, context) -> bool:
        if type(glfw) is not ModuleType or width < 2 or height < 2:
            return False
        raster = self._rasterize(text, width, height, line)
        if raster is None:
            return False
        pixels, image_width, image_height = raster
        mj.mjr_drawPixels(
            pixels.reshape(-1),
            None,
            mj.MjrRect(0, 0, image_width, image_height),
            context,
        )
        return True

    def close(self) -> None:
        self._key = None
        self._raster = None
        self._font_object = None
        self._font_size = None


def _font_scale(window, pixel_width: int) -> int:
    screen_width, _ = glfw.get_window_size(window)
    # MuJoCo fonts are sized in framebuffer pixels, GLFW windows in screen units.
    return min(300, max(100, 50 * round(2 * pixel_width / max(1, screen_width))))


def _panels(
    width: int,
    height: int,
    line: int,
    footer: int,
    resolution: tuple[int, int],
    selected: int | None = None,
):
    """Return framebuffer rectangles in top-left reading order, preserving each view's aspect."""
    indices = range(4) if selected is None else (selected,)
    side = 2 if selected is None else 1
    gap = max(2, line // 5)
    for cell, index in enumerate(indices):
        col, row = cell % side, side - 1 - cell // side
        x, y = col * width // side, footer + row * (height - footer) // side
        cell_w = (col + 1) * width // side - x
        cell_h = footer + (row + 1) * (height - footer) // side - y
        source_w, source_h = _OVERVIEW_SIZE if index == 0 else resolution
        scale = max(
            0.0, min((cell_w - gap) / source_w, (cell_h - line - gap) / source_h)
        )
        view_w, view_h = round(source_w * scale), round(source_h * scale)
        bottom = y + (cell_h - line - view_h) // 2
        yield (
            index,
            mj.MjrRect(x + (cell_w - view_w) // 2, bottom, view_w, view_h),
            mj.MjrRect(x, y + cell_h - line, cell_w, line),
        )


def _camera_axes(camera):
    az, el = radians(camera.azimuth), radians(camera.elevation)
    forward = (cos(el) * cos(az), cos(el) * sin(az), sin(el))
    right = (sin(az), -cos(az), 0)
    return np.array([right, np.cross(right, forward), forward])


_HEAD_LABEL_OFFSET = (0, 0, 0.055)
_IDENTITY = np.eye(3).ravel()
_BOX_COLORS = {
    "left_arm": (0.20, 0.78, 1.00, 1.0),
    "right_arm": (1.00, 0.33, 0.07, 1.0),
}


def _workspace_boxes(safety: XArmSafetyConfig | None):
    """Prepare display geometry in torso coordinates, the simulation world frame."""
    boxes, corners = [], []
    if safety is not None:
        for arm, bounds in safety.tcp_bounds_m.items():
            low, high = np.asarray(bounds.minimum), np.asarray(bounds.maximum)
            color = np.array(_BOX_COLORS.get(arm, (0.80, 0.88, 0.76, 1.0)), np.float32)
            boxes.append(((high - low) / 2, (high + low) / 2, color))
            corners.extend(product(*zip(low, high, strict=True)))
    return boxes, np.asarray(corners).reshape(-1, 3)


def _overview_camera(model, data, camera_ids, corners):
    """Frame the head, arms and complete TCP bounds from above and in front."""
    camera = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, camera)
    camera.azimuth, camera.elevation = 155, -32
    basis = _camera_axes(camera)
    points = (
        np.vstack(
            (
                data.xpos[1:],
                data.geom_xpos[model.geom_type == mj.mjtGeom.mjGEOM_MESH],
                data.cam_xpos[camera_ids],
                data.cam_xpos[camera_ids[0]] + _HEAD_LABEL_OFFSET,
                corners,
            )
        )
        @ basis.T
    )
    aspect = _OVERVIEW_SIZE[0] / _OVERVIEW_SIZE[1]
    tan_half_fov = tan(radians(model.vis.global_.fovy) / 2)
    slopes = np.array([aspect * tan_half_fov, tan_half_fov])
    # Fit the four sloping frustum planes, with 10 cm around the landmarks.
    xy, depth = points[:, :2], points[:, 2:]
    lower = (xy + depth * slopes).min(axis=0) - 0.10
    upper = (xy - depth * slopes).max(axis=0) + 0.10
    eye_depth = np.min((lower - upper) / (2 * slopes))
    target_depth = (depth.min() + depth.max()) / 2
    camera.lookat[:] = np.append((lower + upper) / 2, target_depth) @ basis
    camera.distance = target_depth - eye_depth
    return camera


def _head_guides(scene, data, camera_ids, label: str) -> None:
    """Mark the physical optical axes and label their midpoint in this display scene."""
    if scene.ngeom + 3 > scene.maxgeom:
        return
    center, left, right = camera_ids
    size, rotation = np.zeros(3), np.eye(3).ravel()
    cyan = np.array((0.12, 0.82, 0.90, 0.9), dtype=np.float32)
    for eye in (left, right):
        origin = data.cam_xpos[eye]
        forward = -data.cam_xmat[eye].reshape(3, 3)[:, 2]
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ARROW, size, origin, rotation, cyan)
        # Leave the lens face visible when the operator zooms in on the housing.
        mj.mjv_connector(
            geom,
            mj.mjtGeom.mjGEOM_ARROW,
            0.004,
            origin + 0.035 * forward,
            origin + 0.16 * forward,
        )
        geom.category = mj.mjtCatBit.mjCAT_DECOR
        geom.emission = 0.4
        scene.ngeom += 1
    geom = scene.geoms[scene.ngeom]
    pos = data.cam_xpos[center] + _HEAD_LABEL_OFFSET
    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_LABEL, size, pos, rotation, np.ones(4))
    geom.label = label
    scene.ngeom += 1


def _geom_id(model, name) -> int | None:
    if not isinstance(name, str) or not name:
        return None
    geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name)
    return geom_id if geom_id >= 0 else None


def _closest_pair_points(model, data, pair: dict):
    """Compute the live witness points for a certified pair identified by name."""
    geom1 = _geom_id(model, pair.get("geom1"))
    geom2 = _geom_id(model, pair.get("geom2"))
    if geom1 is None or geom2 is None:
        return None
    fromto = np.zeros(6)
    try:
        distance = float(mj.mj_geomDistance(model, data, geom1, geom2, 0.5, fromto))
    except Exception:  # noqa: BLE001 - an unsupported pair simply has no overlay.
        return None
    if not isfinite(distance) or not np.all(np.isfinite(fromto)):
        return None
    return fromto[:3].copy(), fromto[3:].copy(), distance


def _distance_band_color(distance: float, margin: float) -> np.ndarray:
    # The certified clearance also includes gripper envelopes. For the visual
    # band, raw physical distance is easier to interpret: red inside the nominal
    # margin, amber within one additional margin, green beyond that.
    if distance <= margin:
        return np.array((1.00, 0.08, 0.03, 0.95), dtype=np.float32)
    if distance <= 2 * margin:
        return np.array((1.00, 0.72, 0.05, 0.90), dtype=np.float32)
    return np.array((0.20, 0.95, 0.28, 0.85), dtype=np.float32)


def _label(rect, text, background, context) -> None:
    mj.mjr_label(
        rect, mj.mjtFont.mjFONT_NORMAL, text, *background, 1, 0.94, 0.97, 0.98, context
    )


def _status_lines(text: str, width: int, context) -> list[str]:
    """Keep explicit line breaks and fit long feedback into the available pixels."""
    lines = []
    widths = context.charWidth
    for raw in text.splitlines():
        # MuJoCo's bitmap font provides printable ASCII glyphs.
        line = "".join(c if " " <= c <= "~" else "?" for c in raw)
        glyphs = [int(widths[ord(c)]) for c in line]
        if sum(glyphs) > width:
            lines.extend(wrap(line, max(1, width // max(glyphs))))
        else:
            lines.append(line)
    return lines or [""]


class TeleopWindow:
    """Own the desktop window. Create, poll, draw and close it on the main thread."""

    def __init__(self, backend: MujocoBackend, safety: XArmSafetyConfig | None = None):
        if current_thread() is not main_thread():
            raise RuntimeError("Create the keyboard window on the Python main thread")
        self._model, self._data = backend.model, backend.data
        self._events: list[tuple[str, bool]] = []
        self._shifts: set[int] = set()
        self._reported_close = False
        self._selected: int | None = None
        self._overview_panel: tuple[Any, int, int] | None = None
        self._drag: tuple[float, float] | None = None
        self._head_ids = [
            self._model.camera(f"head_{side}").id
            for side in ("center", "left", "right")
        ]
        self._boxes, corners = _workspace_boxes(safety)
        margin = (
            getattr(safety, "collision_margin_m", 0.02) if safety is not None else 0.02
        )
        self._distance_margin = margin if isfinite(margin) and margin > 0 else 0.02
        self._closest_pair: dict | None = None
        self._home = _overview_camera(self._model, self._data, self._head_ids, corners)
        self._views = [("1 Overview", copy(self._home))]
        for title, cam_id in zip(
            ("2 Virtual center", "3 Stereo left", "4 Stereo right"),
            self._head_ids,
            strict=True,
        ):
            camera = mj.MjvCamera()
            camera.type = mj.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = cam_id
            self._views.append((title, camera))
        w, h = self._model.cam_resolution[self._head_ids[0]]
        self._sensor_size = int(w), int(h)
        has_zed = (
            mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_GEOM, "zed_mini/housing") >= 0
        )
        self._head_label = "ZED Mini" if has_zed else "Head rig"
        window_title = "Body integration - Keyboard" + (
            " - ZED Mini" if has_zed else ""
        )
        self._sensor_option = mj.MjvOption()
        self._overview_option = mj.MjvOption()
        for option, visible in ((self._sensor_option, 0), (self._overview_option, 1)):
            option.geomgroup[OVERVIEW_GROUP] = visible
            option.sitegroup[OVERVIEW_GROUP] = visible
        self._scene = mj.MjvScene(self._model, maxgeom=2000)
        # Avoid a shadow pass per panel. Capture owns a separate scene.
        self._scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        self._japanese_overlay = _JapaneseOverlay()

        with ExitStack() as setup:
            if not glfw.init():
                raise RuntimeError("GLFW could not initialize a desktop display")
            setup.callback(glfw.terminate)
            # An offscreen GLFW renderer may have left the invisible-window hint set.
            glfw.default_window_hints()
            if sys.platform == "darwin":
                # Render the four desktop views at window resolution on Retina displays.
                glfw.window_hint(glfw.SCALE_FRAMEBUFFER, glfw.FALSE)
            w, h = 1040, 800
            monitor = glfw.get_primary_monitor()
            if monitor:
                _, _, work_w, work_h = glfw.get_monitor_workarea(monitor)
                w, h = min(w, work_w * 9 // 10), min(h, work_h * 9 // 10)
            window = glfw.create_window(w, h, window_title, None, None)
            if not window:
                raise RuntimeError("GLFW could not create the keyboard window")
            setup.callback(glfw.destroy_window, window)
            self._window = window
            glfw.set_window_size_limits(
                window, min(w, 720), min(h, 440), glfw.DONT_CARE, glfw.DONT_CARE
            )
            glfw.make_context_current(window)
            # The caller paces the control loop independently of the display refresh.
            glfw.swap_interval(0)
            pixel_width, _ = glfw.get_framebuffer_size(window)
            self._context = mj.MjrContext(self._model, _font_scale(window, pixel_width))
            setup.callback(self._context.free)
            setup.callback(glfw.make_context_current, window)
            glfw.set_key_callback(window, self._on_key)
            glfw.set_mouse_button_callback(window, self._on_button)
            glfw.set_cursor_pos_callback(window, self._on_cursor)
            glfw.set_scroll_callback(window, self._on_scroll)
            glfw.set_window_focus_callback(window, self._on_focus)
            glfw.set_window_close_callback(window, self._on_close)
            self._cleanup = setup.pop_all()

    def _on_key(self, window, key, scancode, action, mods) -> None:
        if action not in (glfw.PRESS, glfw.RELEASE):
            return
        down = action == glfw.PRESS
        if key in _VIEW_KEYS:
            if down:
                self._selected = _VIEW_KEYS[key]
                self._drag = None
                self._overview_panel = None
                if self._selected is None:
                    self._views[0] = (self._views[0][0], copy(self._home))
        elif key in _SHIFT_KEYS:
            was_down = bool(self._shifts)
            if down:
                self._shifts.add(key)
            else:
                self._shifts.discard(key)
            if bool(self._shifts) != was_down:
                self._events.append(("SHIFT", bool(self._shifts)))
        elif key in _KEYS:
            self._events.append((_KEYS[key], down))

    def _on_focus(self, window, focused) -> None:
        if not focused:
            self._drag = None
            self._shifts.clear()
            self._events.append(("FOCUS_LOST", True))

    def _overview_pointer(self, window, x, y) -> tuple[float, float] | None:
        """Map GLFW screen units to the last drawn viewport, in units of its height."""
        if self._overview_panel is None:
            return None
        rect, width, height = self._overview_panel
        if glfw.get_framebuffer_size(window) != (width, height):
            return None
        screen_w, screen_h = glfw.get_window_size(window)
        if not screen_w or not screen_h:
            return None
        # The cursor starts at the top left; MuJoCo rectangles start at the bottom left.
        x = x * width / screen_w - rect.left
        y = y * height / screen_h - (height - rect.bottom - rect.height)
        if 0 <= x < rect.width and 0 <= y < rect.height:
            return (x - rect.width / 2) / rect.height, (
                y - rect.height / 2
            ) / rect.height
        return None

    def _on_button(self, window, button, action, mods) -> None:
        if button == glfw.MOUSE_BUTTON_LEFT:
            self._drag = None
            if action == glfw.PRESS:
                self._drag = self._overview_pointer(
                    window, *glfw.get_cursor_pos(window)
                )

    def _on_cursor(self, window, x, y) -> None:
        if self._drag is not None:
            previous = self._drag
            self._drag = self._overview_pointer(window, x, y)
            if self._drag is not None:
                dx, dy = self._drag[0] - previous[0], self._drag[1] - previous[1]
                camera = self._views[0][1]
                camera.azimuth -= 180 * dx
                camera.elevation = np.clip(camera.elevation - 180 * dy, -89, 89)

    def _on_scroll(self, window, dx, dy) -> None:
        pointer = self._overview_pointer(window, *glfw.get_cursor_pos(window))
        if pointer is None:
            return
        camera = self._views[0][1]
        distance = np.clip(
            camera.distance * 0.86 ** np.clip(dy, -10, 10),
            0.25 * self._home.distance,
            4 * self._home.distance,
        )
        # Move the eye along the cursor's ray so a small part stays under the pointer.
        scale = 2 * tan(radians(self._model.vis.global_.fovy) / 2)
        right, up, _ = _camera_axes(camera)
        camera.lookat[:] += (
            (camera.distance - distance)
            * scale
            * (pointer[0] * right - pointer[1] * up)
        )
        camera.distance = distance

    def _on_close(self, window) -> None:
        if not self._reported_close:
            self._events.append(("CLOSE", True))
            self._reported_close = True

    def poll(self) -> list[tuple[str, bool]]:
        """Return all new press/release edges and window events in delivery order."""
        if self._window is None:
            return []
        glfw.poll_events()
        # GLFW does not invoke the close callback for a programmatic close flag.
        if not self._reported_close and glfw.window_should_close(self._window):
            self._on_close(self._window)
        events, self._events = self._events, []
        return events

    def key_states(self) -> dict[str, bool]:
        """Return the physical key state at the most recent event-queue drain."""
        window = self._window
        if window is None:
            return {}
        states = {
            name: glfw.get_key(window, code) == glfw.PRESS
            for code, name in _KEYS.items()
        }
        states["SHIFT"] = any(
            glfw.get_key(window, code) == glfw.PRESS for code in _SHIFT_KEYS
        )
        return states

    def set_closest_pair(self, pair: dict | None) -> None:
        """Update the certified closest-pair overlay consumed by the next draw."""
        self._closest_pair = dict(pair) if pair else None

    def _draw_closest_pair(self) -> None:
        pair = self._closest_pair
        if pair is None or self._scene.ngeom >= self._scene.maxgeom:
            return
        found = _closest_pair_points(self._model, self._data, pair)
        if found is None:
            return
        first, second, measured = found
        distance = pair.get("distance_m")
        if not isinstance(distance, (int, float)) or not isfinite(distance):
            distance = measured
        geom = self._scene.geoms[self._scene.ngeom]
        midpoint = (first + second) / 2
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_LINE,
            np.zeros(3),
            midpoint,
            _IDENTITY,
            _distance_band_color(float(distance), self._distance_margin),
        )
        mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_LINE, 0.004, first, second)
        geom.category = mj.mjtCatBit.mjCAT_DECOR
        geom.emission = 0.55
        self._scene.ngeom += 1

    def start_rendering(self) -> RenderWorker:
        """Transfer GL ownership while the main thread continues to poll GLFW."""
        # Process startup before the first deadline, preserving queued key edges.
        glfw.poll_events()
        return RenderWorker(self)

    def draw(self, status_text: str) -> None:
        """Render the current physics state and controls into the desktop framebuffer."""
        window = self._window
        if window is None:
            return
        width, height = glfw.get_framebuffer_size(window)
        if not width or not height:
            return
        self._draw(status_text, width, height, _font_scale(window, width))

    def _draw(self, status_text: str, width: int, height: int, font_scale: int) -> None:
        window = self._window
        assert window is not None
        # RGB capture can switch to another GL context between display frames.
        glfw.make_context_current(window)
        ctx = self._context
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW, ctx)
        if font_scale != ctx.fontScale:
            mj.mjr_changeFont(font_scale, ctx)
        line = ctx.charHeight + max(4, ctx.charHeight // 4)
        status = _status_lines(status_text, width, ctx)
        controls = _status_lines("\n".join(_CONTROLS), width, ctx)
        footer = line * (len(status) + len(controls))
        mj.mjr_rectangle(mj.MjrRect(0, 0, width, height), *_BACKGROUND, 1)
        previous_option = None
        for index, viewport, bar in _panels(
            width, height, line, footer, self._sensor_size, self._selected
        ):
            title, camera = self._views[index]
            option = self._overview_option if index == 0 else self._sensor_option
            if option is previous_option:
                mj.mjv_updateCamera(self._model, self._data, camera, self._scene)
            else:
                mj.mjv_updateScene(
                    self._model,
                    self._data,
                    option,
                    None,
                    camera,
                    mj.mjtCatBit.mjCAT_ALL,
                    self._scene,
                )
                previous_option = option
            if index == 0:
                _head_guides(self._scene, self._data, self._head_ids, self._head_label)
                for size, center, color in self._boxes:
                    if self._scene.ngeom >= self._scene.maxgeom:
                        break
                    geom = self._scene.geoms[self._scene.ngeom]
                    mj.mjv_initGeom(
                        geom, mj.mjtGeom.mjGEOM_LINEBOX, size, center, _IDENTITY, color
                    )
                    geom.category = mj.mjtCatBit.mjCAT_DECOR
                    geom.emission = 0.35
                    self._scene.ngeom += 1
                self._draw_closest_pair()
                self._overview_panel = viewport, width, height
            mj.mjr_render(viewport, self._scene, ctx)
            _label(bar, title, _HEADER, ctx)
        for row, text in enumerate(reversed(status), start=len(controls)):
            _label(mj.MjrRect(0, row * line, width, line), text, _HEADER, ctx)
        japanese = self._japanese_overlay.draw(
            "\n".join(_CONTROLS_JA), width, height, line, ctx
        )
        if not japanese:
            for row, text in enumerate(reversed(controls)):
                _label(mj.MjrRect(0, row * line, width, line), text, _BACKGROUND, ctx)
        glfw.swap_buffers(window)

    def close(self) -> None:
        """Release the render context, window and GLFW resources, in that order."""
        self._window = None
        self._japanese_overlay.close()
        self._cleanup.close()


def _detach_context() -> None:
    # GLFW accepts a null pointer to release a context, unlike its Python stub.
    glfw.make_context_current(cast(Any, None))


class RenderWorker:
    """One GL owner, one outstanding preview and bounded pre-command snapshots."""

    _MAX_SNAPSHOTS = 5

    def __init__(self, window: TeleopWindow):
        if window._window is None:
            raise RuntimeError("Cannot render a closed window")
        self._handle = window._window
        self.window = window
        self._free: SimpleQueue[Any] = SimpleQueue()
        # Reserve two slots up front for a simultaneous preview and capture.
        for _ in range(2):
            self._free.put(mj.MjData(window._model))
        self._allocated = 2
        self._preview: Future | None = None
        self._camera_scene = mj.MjvScene(window._model, maxgeom=10000)
        self._camera_option = mj.MjvOption()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="keyboard-gl"
        )
        _detach_context()

    def _snapshot(self):
        try:
            data = self._free.get_nowait()
        except Empty:
            if self._allocated >= self._MAX_SNAPSHOTS:
                raise RuntimeError("RGB snapshot queue is full")
            data = mj.MjData(self.window._model)
            self._allocated += 1
        mj.mj_copyData(data, self.window._model, self.window._data)
        return data

    def check(self) -> None:
        if self._preview is not None and self._preview.done():
            selected, panel = self._preview.result()
            if selected == self.window._selected:
                self.window._overview_panel = panel
            self._preview = None

    def draw(self, status_text: str) -> None:
        self.check()
        if (
            self._preview is not None
            or self._free.empty()
            and self._allocated >= self._MAX_SNAPSHOTS
        ):
            return
        window = self._handle
        width, height = glfw.get_framebuffer_size(window)
        if not width or not height:
            return
        # Camera gestures and overlay updates remain on the event thread.
        frame = copy(self.window)
        frame._data = self._snapshot()
        frame._views = [(name, copy(camera)) for name, camera in self.window._views]
        self._preview = self._executor.submit(
            self._display, frame, status_text, width, height, _font_scale(window, width)
        )

    def _display(
        self, frame: TeleopWindow, text: str, width: int, height: int, scale: int
    ):
        try:
            frame._draw(text, width, height, scale)
            return frame._selected, frame._overview_panel
        finally:
            self._free.put(frame._data)

    def capture(self, names: tuple[str, ...]) -> PendingRGB:
        width, height = self.window._sensor_size
        data = self._snapshot()
        return PendingRGB(
            width * height * 3 * len(names),
            self._executor.submit(self._render, data, names),
        )

    def _render(self, data, names: tuple[str, ...]):
        start = monotonic_ns()
        window = self.window
        width, height = window._sensor_size
        ctx = window._context
        try:
            glfw.make_context_current(self._handle)
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
            if (
                ctx.currentBuffer != mj.mjtFramebuffer.mjFB_OFFSCREEN
                or width > ctx.offWidth
                or height > ctx.offHeight
            ):
                raise RuntimeError("Head camera framebuffer unavailable")
            rect = mj.MjrRect(0, 0, width, height)
            images = {}
            camera = mj.MjvCamera()
            camera.type = mj.mjtCamera.mjCAMERA_FIXED
            for name in names:
                camera.fixedcamid = window._model.camera(name).id
                mj.mjv_updateScene(
                    window._model,
                    data,
                    self._camera_option,
                    None,
                    camera,
                    mj.mjtCatBit.mjCAT_ALL,
                    self._camera_scene,
                )
                mj.mjr_render(rect, self._camera_scene, ctx)
                rgb = np.empty((height, width, 3), dtype=np.uint8)
                mj.mjr_readPixels(rgb, None, rect, ctx)
                images[name] = np.ascontiguousarray(rgb[::-1])
            return images, start, monotonic_ns()
        finally:
            self._free.put(data)

    def close(self) -> None:
        # Release the context on its owner before GLFW destroys it on the main thread.
        release = self._executor.submit(_detach_context)
        self._executor.shutdown(wait=True)
        release.result()
        glfw.make_context_current(self._handle)
        self.check()
