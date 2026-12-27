"""The 3D window. open_viewer() returns one of two looks with the same few methods:

  * "classic" (default): MuJoCo's own viewer. It draws on its own thread, so it never holds up
    the physics or the webcam window.
  * "studio": MuJoCo's physically based renderer (Filament), with soft shadows and real
    material reflections. Nicer for demos and pictures, but it draws in the app's main loop, so
    everything updates less often.

    with open_viewer(arm, "classic", "table") as viewer:
        while viewer.is_running():
            ...step physics...
            viewer.sync()
            for key in viewer.keys(): ...

Mouse: left-drag = rotate, right-drag = move, wheel = zoom.

Filament draws straight into a plain window we create with GLFW (no copying pixels back, which
is slow). The look itself (light strength, shadow type, colours) is stored in the model, see
<custom> in models/build_model.py.
"""
from __future__ import annotations

import contextlib
import ctypes
import math
import sys

import mujoco
import numpy as np

# Viewer cameras: lookat, distance, azimuth, elevation. All look from behind the robot except
# "front", so its right arm is on the right of the screen, like you in the mirrored webcam.
CAMERAS = {
    "table": ((0.42, 0.0, 1.05), 1.3, 0, -72),    # steep view of the hands and the table
    "body": ((0.15, 0.0, 1.2), 2.0, 15, -18),     # over the shoulder
    "front": ((0.14, 0.0, 1.27), 1.75, 155, -9),  # facing the robot, for demos and pictures
}


def set_camera(cam: mujoco.MjvCamera, name: str) -> None:
    lookat, cam.distance, cam.azimuth, cam.elevation = CAMERAS[name]
    cam.lookat[:] = lookat


class StudioViewer:
    def __init__(self, model, data, camera: str = "table", size=(1100, 700), title="Bionic Arm"):
        import glfw
        from mujoco import mjrf
        with contextlib.suppress(ImportError):
            from mujoco.studio import window as _  # noqa: F401  (registers Filament's built-in files)
        from mujoco.rendering.filament import model_scene
        self.glfw, self.mjrf = glfw, mjrf
        self.model, self.data = model, data
        self.cam = mujoco.MjvCamera()
        set_camera(self.cam, camera)
        self._keys: list[str] = []
        self._mouse: tuple[float, float] | None = None
        self._frame = None

        if not glfw.init():
            raise RuntimeError("could not start GLFW")
        glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)      # Filament brings its own graphics context
        self.window = glfw.create_window(*size, title, None, None)
        glfw.window_hint(glfw.CLIENT_API, glfw.OPENGL_API)  # don't surprise other GLFW users
        if not self.window:
            raise RuntimeError("could not open a window")
        glfw.set_char_callback(self.window, lambda w, c: self._keys.append(chr(c).lower()))
        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_cursor_pos_callback(self.window, self._on_move)
        glfw.set_scroll_callback(self.window, self._on_scroll)

        hwnd = glfw.get_win32_window(self.window)
        hwnd = hwnd if isinstance(hwnd, int) else ctypes.cast(hwnd, ctypes.c_void_p).value
        self.ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL, native_window=hwnd))
        self.scene = self.ctx.create_scene(mjrf.SceneParams())
        self.parts = model_scene.ModelScene(self.ctx, model, self.scene)
        self.request = mjrf.RenderRequest()
        self.request.scene = self.scene

    # -- same interface as mujoco.viewer's passive handle ------------------------
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def is_running(self) -> bool:
        return self.window is not None and not self.glfw.window_should_close(self.window)

    def lock(self):
        return contextlib.nullcontext()    # everything happens on one thread here

    def keys(self) -> list[str]:
        out, self._keys = self._keys, []
        return out

    def sync(self) -> None:
        self.glfw.poll_events()
        w, h = self.glfw.get_framebuffer_size(self.window)
        if w < 2 or h < 2:                 # minimised
            return
        if self._frame is not None:        # let the graphics chip work while we do physics
            self.ctx.wait_for_frame(self._frame)
        self.parts.update(self.data)
        self.request.viewport.width, self.request.viewport.height = w, h
        self.request.camera = self._camera(w / h)
        self._frame = self.ctx.render([self.request], [])

    def close(self) -> None:
        if self.window is None:
            return
        if self._frame is not None:
            self.ctx.wait_for_frame(self._frame)
        self.request = self.parts = self.scene = self.ctx = None   # free graphics before the window
        self.glfw.destroy_window(self.window)
        self.window = None

    # -- camera --------------------------------------------------------------------
    def _camera(self, aspect: float):
        g = mujoco.mjv_camera2GLCamera(self.model, self.data, self.cam)
        return self.mjrf.Camera(
            pos=g.pos, forward=g.forward, up=g.up, frustum_bottom=g.frustum_bottom, frustum_top=g.frustum_top,
            frustum_near=g.frustum_near, frustum_far=g.frustum_far, frustum_center=g.frustum_center,
            frustum_width=0.5 * aspect * (g.frustum_top - g.frustum_bottom), orthographic=g.orthographic, projection=g.projection)

    def _on_key(self, _win, key, _scan, action, _mods) -> None:
        if key == self.glfw.KEY_ESCAPE and action == self.glfw.PRESS:
            self._keys.append("q")

    def _on_scroll(self, _win, _dx, dy) -> None:
        self.cam.distance = float(np.clip(self.cam.distance * 0.92 ** dy, 0.25, 8.0))

    def _on_move(self, win, x, y) -> None:
        last, self._mouse = self._mouse, (x, y)
        if last is None:
            return
        g, h = self.glfw, max(self.glfw.get_window_size(win)[1], 1)
        dx, dy = (x - last[0]) / h, (y - last[1]) / h
        if g.get_mouse_button(win, g.MOUSE_BUTTON_LEFT) == g.PRESS:
            self.cam.azimuth -= 180 * dx
            self.cam.elevation = float(np.clip(self.cam.elevation - 180 * dy, -89, 60))
        elif g.get_mouse_button(win, g.MOUSE_BUTTON_RIGHT) == g.PRESS:
            az, el = math.radians(self.cam.azimuth), math.radians(self.cam.elevation)
            right = np.array([math.sin(az), -math.cos(az), 0.0])
            up = np.array([-math.sin(el) * math.cos(az), -math.sin(el) * math.sin(az), math.cos(el)])
            self.cam.lookat[:] += self.cam.distance * (-dx * right + dy * up)


class ClassicViewer:
    """MuJoCo's own viewer behind the same interface (lighter, works everywhere)."""

    def __init__(self, model, data, camera: str = "table"):
        import mujoco.viewer
        self._keys: list[str] = []
        # Clean view: side panels hidden (Tab = toggle left panel, Shift+Tab = toggle right panel).
        self.handle = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        self.cam = self.handle.cam
        set_camera(self.cam, camera)
        self.is_running, self.lock, self.close = self.handle.is_running, self.handle.lock, self.handle.close

    def sync(self) -> None:
        # Send only the positions. A plain sync() copies the whole model every frame, meshes
        # included (about 4 ms), and the model never changes while the app runs.
        self.handle.sync(state_only=True)

    def keys(self) -> list[str]:
        return []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_viewer(arm, look: str = "classic", camera: str = "table"):
    """look = "classic" or "studio". Falls back to classic if the studio renderer can't start."""
    if look == "studio" and sys.platform == "win32":
        try:
            return StudioViewer(arm.model, arm.data, camera)
        except Exception as e:  # missing package, old graphics driver, ...
            print(f"studio look not available ({e}); using the classic viewer")
    return ClassicViewer(arm.model, arm.data, camera)
