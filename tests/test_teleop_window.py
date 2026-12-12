import os
import sys
from contextlib import closing
from importlib import import_module
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
glfw = pytest.importorskip("glfw")
teleop = import_module("body_integration_toolkit.teleoperators.teleop_window")


@pytest.fixture
def backend(request):
    # Deliberately put the camera IDs in a different order from the display.
    housing = getattr(request, "param", "test_housing")
    model = mj.MjModel.from_xml_string(f"""
        <mujoco>
          <worldbody>
            <camera name="head_right" resolution="320 240" pos=".15 0 2"/>
            <camera name="head_left" resolution="320 240" pos="-.15 0 2"/>
            <camera name="head_center" resolution="320 240" pos="0 0 2"/>
            <light pos="0 0 3" dir="0 0 -1"/>
            <geom type="plane" size="2 2 .05" rgba=".18 .18 .18 1"/>
            <body pos="0 0 .15">
              <joint name="slide" type="slide" axis="1 0 0"/>
              <geom type="sphere" size=".14" rgba=".95 .02 .02 1"/>
            </body>
            <geom type="box" pos="-.32 .22 .08" size=".12 .10 .08" rgba=".01 .8 .02 1"/>
            <geom name="{housing}" type="sphere" pos=".32 .22 .1" size=".10"
                  group="5" rgba="1 0 1 1"/>
            <site name="diagnostic" pos="-.32 -.22 .1" size=".10"
                  group="5" rgba="0 1 1 1"/>
          </worldbody>
          <actuator><motor joint="slide"/></actuator>
        </mujoco>""")
    data = mj.MjData(model)
    data.qpos[0] = 0.1
    data.ctrl[0] = 0.2
    mj.mj_forward(model, data)
    return SimpleNamespace(model=model, data=data)


@pytest.fixture
def desktop(monkeypatch):
    # Replace the platform boundary before constructing a window on headless CI.
    platform = Mock(spec=glfw)
    platform.PRESS, platform.RELEASE = glfw.PRESS, glfw.RELEASE
    platform.MOUSE_BUTTON_LEFT = glfw.MOUSE_BUTTON_LEFT
    platform.create_window.return_value = sentinel.window
    platform.get_monitor_workarea.return_value = (0, 0, 1440, 900)
    platform.get_window_size.return_value = (1024, 768)
    platform.get_framebuffer_size.return_value = (2048, 1536)
    platform.window_should_close.return_value = False
    monkeypatch.setattr(teleop, "glfw", platform)
    context = Mock()
    ctx = context.return_value
    ctx.charWidth, ctx.charHeight, ctx.fontScale = [14] * 128, 32, 200
    monkeypatch.setattr(mj, "MjrContext", context)
    for name in ("mjr_setBuffer", "mjr_rectangle", "mjr_label", "mjr_render"):
        monkeypatch.setattr(mj, name, Mock())
    return platform, context


@pytest.mark.parametrize(
    "backend,title",
    [
        ("test_housing", "Body integration - Keyboard"),
        ("zed_mini/housing", "Body integration - Keyboard - ZED Mini"),
    ],
    indirect=["backend"],
)
def test_window_identifies_the_installed_rig(backend, desktop, title):
    platform, _ = desktop
    window = teleop.TeleopWindow(backend)
    try:
        assert platform.create_window.call_args.args[2] == title
    finally:
        window.close()


def test_view_keys_select_only_the_display_and_restore_all_views(
    backend, desktop, monkeypatch
):
    platform, _ = desktop
    seen = []

    def render(rect, scene, ctx):
        objects = [(g.objtype, g.objid) for g in scene.geoms[: scene.ngeom]]
        guides = [g for g in scene.geoms[: scene.ngeom] if g.label == "Head rig"]
        seen.append(
            (
                rect,
                bool(guides),
                (mj.mjtObj.mjOBJ_GEOM, backend.model.geom("test_housing").id)
                in objects,
                (mj.mjtObj.mjOBJ_SITE, backend.model.site("diagnostic").id) in objects,
            )
        )

    monkeypatch.setattr(mj, "mjr_render", render)
    window = teleop.TeleopWindow(backend)
    try:
        key = platform.set_key_callback.call_args.args[1]
        titles = ["1 Overview", "2 Virtual center", "3 Stereo left", "4 Stereo right"]
        key(sentinel.window, glfw.KEY_W, 0, glfw.PRESS, 0)
        for number in (0, 3, 4, 1, 2, 0):
            for action in (glfw.PRESS, glfw.REPEAT, glfw.RELEASE):
                key(sentinel.window, getattr(glfw, f"KEY_{number}"), 0, action, 0)
            window.draw("Ready")
            labels = [call.args[2] for call in mj.mjr_label.call_args_list]
            expected = [number - 1] if number else list(range(4))
            assert [t for t in labels if t in titles] == [titles[i] for i in expected]
            assert [row[1:] for row in seen] == [(i == 0,) * 3 for i in expected]
            if number:
                assert seen[0][0].height > 0.5 * platform.get_framebuffer_size()[1]
            seen.clear()
            mj.mjr_label.reset_mock()
        key(sentinel.window, glfw.KEY_W, 0, glfw.RELEASE, 0)
        assert window.poll() == [("W", True), ("W", False)]
    finally:
        window.close()


def test_mouse_orbits_and_zooms_only_the_drawn_overview(backend, desktop):
    platform, _ = desktop
    with closing(teleop.TeleopWindow(backend)) as window:
        window.draw("Ready")
        camera = window._views[0][1]
        initial = (camera.azimuth, camera.elevation, camera.distance)
        initial_target = camera.lookat.copy()
        button = platform.set_mouse_button_callback.call_args.args[1]
        move = platform.set_cursor_pos_callback.call_args.args[1]
        wheel = platform.set_scroll_callback.call_args.args[1]
        key = platform.set_key_callback.call_args.args[1]
        focus = platform.set_window_focus_callback.call_args.args[1]

        # GLFW cursor coordinates have a top-left origin in 1024 x 768 screen units.
        # The drawn framebuffer is 2048 x 1536. Top left holds the overview.
        def gesture(x, y):
            platform.get_cursor_pos.return_value = (x, y)
            wheel(sentinel.window, 0, 1)
            button(sentinel.window, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
            move(sentinel.window, x + 12, y + 8)
            button(sentinel.window, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)

        for point in ((710, 145), (200, 500), (200, 748), (256, 5), (1, 120)):
            gesture(*point)
        assert (camera.azimuth, camera.elevation, camera.distance) == initial
        gesture(256, 150)
        assert camera.azimuth != initial[0] and camera.elevation != initial[1]
        assert camera.distance < initial[2]
        adjusted = (camera.azimuth, camera.elevation, camera.distance)
        # Losing focus or changing layout in mid-drag must end the gesture.
        button(sentinel.window, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
        focus(sentinel.window, False)
        move(sentinel.window, 278, 170)
        assert window.poll() == [("FOCUS_LOST", True)]
        button(sentinel.window, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
        key(sentinel.window, glfw.KEY_3, 0, glfw.PRESS, 0)
        move(sentinel.window, 280, 168)
        window.draw("Ready")
        gesture(256, 150)
        assert (camera.azimuth, camera.elevation, camera.distance) == adjusted
        key(sentinel.window, glfw.KEY_0, 0, glfw.PRESS, 0)
        restored = window._views[0][1]
        assert (restored.azimuth, restored.elevation, restored.distance) == initial
        np.testing.assert_array_equal(restored.lookat, initial_target)
        assert window.poll() == []


def test_poll_drains_both_key_banks_and_session_events_in_order(backend, desktop):
    platform, _ = desktop
    window = teleop.TeleopWindow(backend)
    try:
        key = platform.set_key_callback.call_args.args[1]
        focus = platform.set_window_focus_callback.call_args.args[1]
        close = platform.set_window_close_callback.call_args.args[1]
        names = [*"WSADEQIKJLOURFYHPN", "ENTER", "ESCAPE"]

        def deliver():
            for name in names:
                code = getattr(glfw, f"KEY_{name}")
                for action in (glfw.PRESS, glfw.REPEAT, glfw.RELEASE):
                    key(sentinel.window, code, 0, action, 0)
            focus(sentinel.window, False)
            focus(sentinel.window, True)
            close(sentinel.window)
            key(sentinel.window, glfw.KEY_W, 0, glfw.RELEASE, 0)
            platform.window_should_close.return_value = True

        platform.poll_events.side_effect = deliver
        assert window.poll() == [
            *((name, down) for name in names for down in (True, False)),
            ("FOCUS_LOST", True),
            ("CLOSE", True),
            ("W", False),
        ]
        platform.poll_events.side_effect = None
        assert window.poll() == []
    finally:
        window.close()


@pytest.mark.parametrize(
    "first,last",
    [
        (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT),
        (glfw.KEY_RIGHT_SHIFT, glfw.KEY_LEFT_SHIFT),
    ],
)
def test_shift_stays_down_until_both_sides_release_and_resets_on_blur(
    backend, desktop, first, last
):
    platform, _ = desktop
    window = teleop.TeleopWindow(backend)
    try:
        key = platform.set_key_callback.call_args.args[1]
        focus = platform.set_window_focus_callback.call_args.args[1]
        key(sentinel.window, first, 0, glfw.PRESS, 0)
        key(sentinel.window, first, 0, glfw.REPEAT, 0)
        key(sentinel.window, last, 0, glfw.PRESS, 0)
        key(sentinel.window, first, 0, glfw.RELEASE, 0)
        assert window.poll() == [("SHIFT", True)]
        key(sentinel.window, last, 0, glfw.RELEASE, 0)
        assert window.poll() == [("SHIFT", False)]

        key(sentinel.window, first, 0, glfw.PRESS, 0)
        focus(sentinel.window, False)
        key(sentinel.window, last, 0, glfw.PRESS, 0)
        key(sentinel.window, last, 0, glfw.RELEASE, 0)
        assert window.poll() == [
            ("SHIFT", True),
            ("FOCUS_LOST", True),
            ("SHIFT", True),
            ("SHIFT", False),
        ]
    finally:
        window.close()


def test_failed_context_creation_destroys_window_and_terminates(backend, desktop):
    platform, create_context = desktop
    create_context.side_effect = RuntimeError("GL allocation failed")
    with pytest.raises(RuntimeError, match="GL allocation"):
        teleop.TeleopWindow(backend)
    platform.destroy_window.assert_called_once_with(sentinel.window)
    platform.terminate.assert_called_once_with()


def test_japanese_overlay_blits_one_cached_contiguous_rgb_raster(monkeypatch):
    overlay = teleop._JapaneseOverlay()
    raster = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    rasterize = Mock(return_value=(raster, 3, 2))
    monkeypatch.setattr(overlay, "_make_raster", rasterize)
    draw_pixels = Mock()
    monkeypatch.setattr(mj, "mjr_drawPixels", draw_pixels)

    for _ in range(3):
        assert overlay.draw("日本語", 20, 20, 10, sentinel.context)

    assert rasterize.call_count == 1
    assert draw_pixels.call_count == 3
    for call in draw_pixels.call_args_list:
        rgb, depth, rect, context = call.args
        assert depth is None
        assert (rect.left, rect.bottom, rect.width, rect.height) == (0, 0, 3, 2)
        assert context is sentinel.context
        np.testing.assert_array_equal(rgb.reshape(2, 3, 3), raster)
        assert rgb.flags.c_contiguous


def test_japanese_overlay_reports_missing_font_and_propagates_blit_errors(monkeypatch):
    overlay = teleop._JapaneseOverlay()
    rasterize = Mock(return_value=None)
    monkeypatch.setattr(overlay, "_rasterize", rasterize)
    draw_pixels = Mock()
    monkeypatch.setattr(mj, "mjr_drawPixels", draw_pixels)
    assert not overlay.draw("日本語", 20, 20, 10, sentinel.context)
    draw_pixels.assert_not_called()

    raster = np.zeros((1, 1, 3), dtype=np.uint8)
    rasterize.return_value = (raster, 1, 1)
    draw_pixels.side_effect = RuntimeError("window pixel blit failed")
    with pytest.raises(RuntimeError, match="window pixel blit failed"):
        overlay.draw("日本語", 20, 20, 10, sentinel.context)


def test_window_draws_japanese_or_ascii_controls_exclusively(
    backend, desktop, monkeypatch
):
    window = teleop.TeleopWindow(backend)
    try:

        def labels():
            return [call.args[2] for call in mj.mjr_label.call_args_list]

        overlay_draw = Mock(return_value=True)
        monkeypatch.setattr(window._japanese_overlay, "draw", overlay_draw)
        window.draw("Ready")
        assert set(teleop._CONTROLS).isdisjoint(labels())

        mj.mjr_label.reset_mock()
        overlay_draw.return_value = False
        window.draw("Ready")
        assert set(teleop._CONTROLS) <= set(labels())
    finally:
        window.close()


def _project(scene, points, aspect):
    """Project world landmarks into the actual renderer frustum, from bottom left."""
    camera = mj.mjv_averageCamera(*scene.camera)
    offsets = np.asarray(points) - camera.pos
    depth = offsets @ camera.forward
    assert np.all(depth > 0)
    height = depth * (camera.frustum_top - camera.frustum_bottom) / camera.frustum_near
    right = np.cross(camera.forward, camera.up)
    return 0.5 + (offsets @ right) / (aspect * height), 0.5 + (
        offsets @ camera.up
    ) / height


def test_initial_xarm_overview_frames_the_head_mounts_elbows_and_tools(desktop):
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from body_integration_toolkit.bodies.configuration import load_body

    root = Path(__file__).resolve().parents[1]
    body = load_body(root / "configs/bodies/dual_xarm7.yaml")
    with (
        closing(
            MujocoBackend(
                body.arms,
                root / "models/xarm7",
                head_rig=body.head_camera,
                camera_mounts=body.camera_mounts,
                frame_model=body.frame_model,
                batch_safety_config=body.safety,
            )
        ) as sim,
        closing(teleop.TeleopWindow(sim, body.safety)) as window,
    ):
        scene = window._scene
        mj.mjv_updateScene(
            sim.model,
            sim.data,
            window._overview_option,
            None,
            window._views[0][1],
            mj.mjtCatBit.mjCAT_ALL,
            scene,
        )
        eye_ids = [
            sim.model.camera(f"head_{side}").id for side in ("center", "left", "right")
        ]
        teleop._head_guides(scene, sim.data, eye_ids, "Head rig")
        arrows = [
            g for g in scene.geoms[: scene.ngeom] if g.type == mj.mjtGeom.mjGEOM_ARROW
        ]
        for arrow, eye in zip(arrows, eye_ids[1:], strict=True):
            axis = -sim.data.cam_xmat[eye].reshape(3, 3)[:, 2]
            offset = arrow.pos - sim.data.cam_xpos[eye]
            clearance = offset @ axis
            assert 0.02 < clearance < 0.05
            np.testing.assert_allclose(offset, clearance * axis, atol=1e-6)
            np.testing.assert_allclose(arrow.mat[:, 2], axis, atol=1e-6)

        points = [*sim.data.cam_xpos[eye_ids], scene.geoms[scene.ngeom - 1].pos]
        for arm in body.arms:
            for part in ("link_base", "link3", "link7"):
                points.append(sim.data.xpos[sim.model.body(f"{arm.id}/{part}").id])
        assert body.safety is not None
        bounds = body.safety.tcp_bounds_m
        for box in bounds.values():
            points.extend(product(*zip(box.minimum, box.maximum, strict=True)))
        u, v = _project(scene, points, 1.6)
        assert np.all((0.04 < u) & (u < 0.96) & (0.04 < v) & (v < 0.96))
        assert np.ptp(u) > 0.50 and np.ptp(v) > 0.65

        # Scroll over the head on a 2x framebuffer; it must remain at the same pixel.
        rendered = []

        def inspect_boxes(rect, scene, ctx):
            rendered.append(
                [
                    (g.pos.copy(), g.size.copy(), g.rgba.copy(), g.category)
                    for g in scene.geoms[: scene.ngeom]
                    if g.type == mj.mjtGeom.mjGEOM_LINEBOX
                ]
            )

        mj.mjr_render.side_effect = inspect_boxes
        window.draw("Ready")
        overview_boxes, *sensor_boxes = rendered
        assert sensor_boxes == [[], [], []]
        assert len(overview_boxes) == 2
        assert not np.array_equal(overview_boxes[0][2], overview_boxes[1][2])
        for (center, half_size, _, category), box in zip(
            overview_boxes, bounds.values(), strict=True
        ):
            np.testing.assert_allclose(center - half_size, box.minimum, atol=1e-7)
            np.testing.assert_allclose(center + half_size, box.maximum, atol=1e-7)
            assert category == mj.mjtCatBit.mjCAT_DECOR
        rect = mj.mjr_render.call_args_list[0].args[0]
        overview = window._views[0][1]
        head = sim.data.cam_xpos[eye_ids[0]]
        mj.mjv_updateCamera(sim.model, sim.data, overview, scene)
        u, v = _project(scene, head, rect.width / rect.height)
        platform, _ = desktop
        platform.get_cursor_pos.return_value = (
            (rect.left + u * rect.width) / 2,
            (1536 - rect.bottom - v * rect.height) / 2,
        )
        before = overview.distance
        window._on_scroll(sentinel.window, 0, 6)
        assert overview.distance < 0.5 * before
        mj.mjv_updateCamera(sim.model, sim.data, overview, scene)
        np.testing.assert_allclose(
            _project(scene, head, rect.width / rect.height), (u, v), atol=1e-6
        )


@pytest.mark.parametrize(
    "width,height,line", [(720, 440, 26), (891, 983, 26), (2080, 1536, 48)]
)
@pytest.mark.parametrize("resolution", [(320, 240), (713, 501)])
def test_layout_preserves_each_view_and_reserves_chrome(
    width, height, line, resolution
):
    footer = 5 * line
    panels = list(teleop._panels(width, height, line, footer, resolution))
    (_, overview, top_left), (_, _, top_right), (_, left, _), (_, right, _) = panels
    assert top_left.left == 0 < top_right.left == width // 2
    assert top_left.bottom == top_right.bottom
    assert left.left + left.width <= right.left
    assert left.bottom + left.height + line <= overview.bottom
    for i in range(4):
        index, view, label = next(
            teleop._panels(width, height, line, footer, resolution, i)
        )
        assert index == i
        assert view.width > panels[i][1].width and view.height > panels[i][1].height
        panels.append((index, view, label))
    for index, view, label in panels:
        assert view.width > 0 and view.height > 0
        aspect = 1.6 if index == 0 else resolution[0] / resolution[1]
        assert abs(view.width - view.height * aspect) < 1
        assert footer <= view.bottom < view.bottom + view.height <= label.bottom
        assert (
            label.left <= view.left < view.left + view.width <= label.left + label.width
        )
        assert 0 <= label.left < label.left + label.width <= width
        assert label.bottom + label.height <= height


@pytest.mark.skipif(
    os.environ.get("XARM7_TELEOP_WINDOW_TEST") != "1", reason="opt-in desktop window"
)
def test_native_window_displays_color_views_and_keeps_physics_read_only(
    backend, monkeypatch
):
    def physics_state():
        spec = mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mj.mj_stateSize(backend.model, spec))
        mj.mj_getState(backend.model, backend.data, state, spec)
        return state

    # Allocate our own native framebuffer without asking the OS to focus the test window.
    create_window = glfw.create_window

    def create_unfocused(*args):
        glfw.window_hint(glfw.FOCUSED, glfw.FALSE)
        glfw.window_hint(glfw.FOCUS_ON_SHOW, glfw.FALSE)
        return create_window(*args)

    monkeypatch.setattr(glfw, "create_window", create_unfocused)
    before = physics_state()
    window = teleop.TeleopWindow(backend)
    handle = window._window
    status = "left_arm (0.412, 0.531, 1.305) m    right_arm (0.412, -0.531, 1.305) m\ntick 24    RGB sets 1    last capture 24"
    views, labels = [], {}
    expected_titles = [
        "1 Overview",
        "2 Virtual center",
        "3 Stereo left",
        "4 Stereo right",
    ]
    selected = 0
    red_x = {}
    overview_point = (0.0, 0.0)
    render, label, swap = mj.mjr_render, mj.mjr_label, glfw.swap_buffers
    font_loads = []
    gl_resource_calls = []
    allocation_counts = []

    from PIL import ImageFont

    real_truetype = ImageFont.truetype

    def traced_truetype(*args, **kwargs):
        font_loads.append(args[0] if args else "<unknown>")
        return real_truetype(*args, **kwargs)

    from types import ModuleType

    GL: ModuleType | None
    gl_wrappers = {}
    try:
        from OpenGL import GL as gl_module

        GL = gl_module
    except ImportError:
        GL = None
    if GL is not None:
        for name in (
            "glGenTextures",
            "glCreateShader",
            "glCreateProgram",
            "glGenVertexArrays",
            "glGenBuffers",
        ):
            original = getattr(GL, name, None)
            if original is None:
                continue

            def count_allocation(*args, _original=original, _name=name, **kwargs):
                gl_resource_calls.append(_name)
                return _original(*args, **kwargs)

            gl_wrappers[name] = count_allocation

    def render_view(rect, scene, ctx):
        assert not scene.flags[mj.mjtRndFlag.mjRND_SHADOW]
        views.append(rect)
        render(rect, scene, ctx)

    def draw_label(rect, font, text, *args):
        ctx = args[-1]
        assert sum(ctx.charWidth[ord(c)] for c in text) <= rect.width, text
        assert ctx.charHeight <= rect.height
        labels[text] = rect
        label(rect, font, text, *args)

    def inspect_back_buffer(win):
        nonlocal overview_point
        w, h = glfw.get_framebuffer_size(win)
        if sys.platform == "darwin":
            assert (w, h) == glfw.get_window_size(win)
        rgb = np.empty((h, w, 3), dtype=np.uint8)
        mj.mjr_readPixels(rgb, None, mj.MjrRect(0, 0, w, h), window._context)

        def pixels(rect):
            return rgb[
                rect.bottom : rect.bottom + rect.height,
                rect.left : rect.left + rect.width,
            ]

        visible = [expected_titles[selected - 1]] if selected else expected_titles
        assert [t for t in labels if t in expected_titles] == visible
        assert "tick 24    RGB sets 1    last capture 24" in labels
        legend = " ".join(labels)
        assert "left_arm" in legend and "right_arm" in legend
        raster = window._japanese_overlay._raster
        if raster is not None:
            expected, raster_width, raster_height = raster
            np.testing.assert_array_equal(rgb[:raster_height, :raster_width], expected)
            assert set(teleop._CONTROLS).isdisjoint(labels)
            background = np.array(
                [round(channel * 255) for channel in teleop._BACKGROUND], dtype=np.uint8
            )
            ink = np.any(expected != background, axis=-1)
            assert np.sum(ink) > 100
            assert np.sum(np.all(expected > 180, axis=-1)) > 20
        elif sys.platform == "darwin":
            raise AssertionError(
                "A CJK font must be available in the native macOS test"
            )
        else:
            for text in (
                "W/S",
                "A/D",
                "E/Q",
                "I/K",
                "J/L",
                "O/U",
                "Shift",
                "save RGB",
                "rearm",
                "finish",
                "1-4 enlarge",
                "0 reset four views",
                "Drag to orbit",
                "Scroll to zoom",
            ):
                assert text in legend
        for bar in labels.values():
            assert 0 <= bar.left < bar.left + bar.width <= w
            assert 0 <= bar.bottom < bar.bottom + bar.height <= h
            assert np.any(np.all(pixels(bar) > 180, axis=-1))

        # The red marker appears farther right in the left eye and vice versa.
        for title, view in zip(visible, views, strict=True):
            r, g, b = pixels(view).astype(float).transpose(2, 0, 1)
            magenta = (r > 80) & (b > 80) & (g < r / 2) & (g < b / 2)
            assert bool(np.any(magenta)) == (title == "1 Overview")
            if title == "1 Overview":
                screen_w, screen_h = glfw.get_window_size(win)
                overview_point = (
                    (view.left + view.width / 2) * screen_w / w,
                    (h - view.bottom - view.height / 2) * screen_h / h,
                )
                continue
            red = (r > 90) & (g < r / 2) & (b < r / 2)
            green = (g > 80) & (r < g / 2) & (b < g / 2)
            assert np.any(red) and np.any(green)
            x = np.nonzero(red)[1].mean() / view.width
            if title in red_x:
                assert x == pytest.approx(red_x[title], abs=0.01)
            red_x[title] = x
        center, left, right = (red_x[t] for t in expected_titles[1:])
        assert right + 0.03 < center < left - 0.03
        allocation_counts.append((len(font_loads), len(gl_resource_calls)))
        views.clear()
        labels.clear()
        swap(win)

    try:
        window.poll()
        with mj.Renderer(backend.model, 120, 160) as offscreen:
            reference = {}
            for eye in ("head_left", "head_center", "head_right"):
                offscreen.update_scene(backend.data, camera=eye)
                reference[eye] = offscreen.render()
            with monkeypatch.context() as display:
                display.setattr(mj, "mjr_render", render_view)
                display.setattr(mj, "mjr_label", draw_label)
                display.setattr(glfw, "swap_buffers", inspect_back_buffer)
                display.setattr(ImageFont, "truetype", traced_truetype)
                if GL is not None:
                    for name, wrapper in gl_wrappers.items():
                        display.setattr(GL, name, wrapper)
                window.draw(status)
                glfw.set_window_size(handle, 720, 440)
                window.poll()
                window.draw(status)
                # Exercise the real window's gesture path without moving the OS pointer.
                display.setattr(glfw, "get_cursor_pos", lambda _: overview_point)
                window._on_scroll(handle, 0, 0.5)
                window._on_button(handle, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
                window._on_cursor(handle, overview_point[0] + 3, overview_point[1] + 2)
                window._on_button(handle, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
                assert window.poll() == []
                for selected in (1, 2, 3, 4, 0):
                    code = getattr(glfw, f"KEY_{selected}")
                    window._on_key(handle, code, 0, glfw.PRESS, 0)
                    window._on_key(handle, code, 0, glfw.RELEASE, 0)
                    assert window.poll() == []
                    window.draw(status)
            assert len(allocation_counts) >= 3
            assert (
                allocation_counts[-1] == allocation_counts[-2] == allocation_counts[-3]
            )
            if sys.platform == "darwin":
                assert font_loads
            for eye, image in reference.items():
                offscreen.update_scene(backend.data, camera=eye)
                np.testing.assert_array_equal(offscreen.render(), image)
        np.testing.assert_array_equal(physics_state(), before)
        glfw.set_window_should_close(handle, True)
        assert ("CLOSE", True) in window.poll()
        assert ("CLOSE", True) not in window.poll()
    finally:
        window.close()
        window.close()


@pytest.mark.skipif(
    os.environ.get("XARM7_TELEOP_WINDOW_TEST") != "1", reason="opt-in desktop window"
)
def test_async_rgb_freezes_before_command_while_display_is_blocked(
    backend, monkeypatch
):
    from threading import Event

    names = ("head_left", "head_right", "head_center")
    with closing(teleop.TeleopWindow(backend)) as window:
        expected = {}
        with mj.Renderer(backend.model, 240, 320) as reference:
            for name in names:
                reference.update_scene(backend.data, camera=name)
                expected[name] = reference.render()
        entered, release = Event(), Event()
        display = teleop.TeleopWindow._draw

        def blocked(frame, *args):
            entered.set()
            assert release.wait(5)
            display(frame, *args)

        monkeypatch.setattr(teleop.TeleopWindow, "_draw", blocked)
        with closing(window.start_rendering()) as worker:
            try:
                worker.draw("before")
                assert entered.wait(5)
                pending = worker.capture(names)
                backend.data.qpos[0] += 0.4
                mj.mj_forward(backend.model, backend.data)
                window.poll()
                worker.draw("skip")
                assert not pending.result.done()
            finally:
                release.set()
            images, start, end = pending.result.result(timeout=5)
            assert start <= end
            for name in names:
                np.testing.assert_array_equal(images[name], expected[name])
            worker.draw("after")
