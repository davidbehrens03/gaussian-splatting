import os
import math
import numpy as np
from OpenGL.GL import *
from threading import Lock
from argparse import ArgumentParser
from graphdecoviewer import Viewer
from graphdecoviewer.types import ViewerMode
from graphdecoviewer.widgets.image import TorchImage
from graphdecoviewer.widgets.cameras.fps import FPSCamera
from graphdecoviewer.widgets.monitor import PerformanceMonitor
from graphdecoviewer.widgets.opengl.ellipsoid_viewer import EllipsoidViewer
from utils.gaussian_colors import apply_colormap, N_AZ, N_EL, N_BINS, max_entropy


class Dummy(object):
    pass

class GaussianViewer(Viewer):
    def __init__(self, mode: ViewerMode):
        super().__init__(mode)
        self.window_title = "Gaussian Viewer"
        self.gaussian_lock = Lock()

    def import_server_modules(self):
        global torch
        import torch

        global GaussianModel
        from scene import GaussianModel

        global PipelineParams, ModelParams
        from arguments import PipelineParams, ModelParams

        global MiniCam
        from scene.cameras import MiniCam

        global render
        from gaussian_renderer import render

        global getProjectionMatrix
        from utils.graphics_utils import getProjectionMatrix

    def import_client_modules(self):
        super().import_client_modules()

        global imgui_ctx, imgui
        from imgui_bundle import imgui_ctx, imgui

    @classmethod
    def from_ply(cls, model_path, iter, mode: ViewerMode):
        viewer = cls(mode)

        # Read configuration
        viewer.separate_sh = False
        with open(os.path.join(model_path, "cfg_args")) as f:
            params = f.read()
        params = params[10:-1]
        params = params.split(",")
        params = map(lambda x: x.strip(), params)
        params = { key: value for key, value in map(lambda x: x.split("="), params) }

        dataset = Dummy()
        dataset.white_background = params["white_background"] == "True"
        dataset.sh_degree = int(params["sh_degree"])
        #dataset.train_test_exp = params["train_test_exp"] == "True"
        dataset.train_test_exp = params.get("train_test_exp", "False") == "True"

        pipe = Dummy()
        pipe.debug = "debug" in params
        pipe.antialiasing = "antialiasing" in params
        pipe.compute_cov3D_python = "compute_cov3D_python" in params
        pipe.convert_SHs_python = "convert_SHs_python" in params

        viewer.gaussians = GaussianModel(dataset.sh_degree)
        ply_path = os.path.join(model_path, "point_cloud", f"iteration_{iter}", "point_cloud.ply")
        viewer.gaussians.load_ply(ply_path)
        viewer.dataset = dataset
        viewer.pipe = pipe

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        viewer.background = background

        viewer.view_counts, viewer.angular_entropy = viewer._compute_per_gaussian_stats(model_path)
        # Pre-bake both colourmaps before the window opens (triggers matplotlib import here)
        print("Baking colours...")
        viewer.view_colors    = apply_colormap(viewer.view_counts) if viewer.view_counts is not None else None
        # Entropy: absolute [0, log(N_BINS)] so colours are scene-independent
        viewer.entropy_colors = apply_colormap(viewer.angular_entropy, lo=0.0, hi=max_entropy()) if viewer.angular_entropy is not None else None
        print("Ready.")
        return viewer

    def _compute_per_gaussian_stats(self, model_path):
        """Render each training camera once; accumulate per-Gaussian view counts and
        angular entropy in a single pass.

        Angular entropy measures the diversity of viewing directions for each Gaussian.
        Viewing directions are binned onto a sphere (N_AZ × N_EL bins), then
        H = -Σ p_i log(p_i) is computed per Gaussian.  High entropy means the point
        was seen from many different directions (well-constrained geometry).  Low entropy
        means it was always seen from roughly the same angle (prone to spike artefacts).
        """
        import json
        cameras_path = os.path.join(model_path, "cameras.json")
        if not os.path.exists(cameras_path):
            print("Warning: cameras.json not found. View Count and Angular Entropy modes will be unavailable.")
            return None, None

        with open(cameras_path) as f:
            cameras_data = json.load(f)

        n_cams      = len(cameras_data)
        n_gaussians = self.gaussians.get_xyz.shape[0]
        view_counts = torch.zeros(n_gaussians, device="cuda")
        bin_counts  = torch.zeros(n_gaussians, N_BINS, device="cuda")
        gauss_xyz   = self.gaussians.get_xyz.detach()   # (N, 3), stays on GPU

        znear, zfar = 0.01, 100.0
        log_every = max(1, n_cams // 20)
        print(f"Computing per-Gaussian stats from {n_cams} cameras...")

        for i, cam_data in enumerate(cameras_data):
            width    = cam_data["width"]
            height   = cam_data["height"]
            fx       = cam_data["fx"]
            fy       = cam_data["fy"]

            # cameras.json stores C2W: position = camera origin, rotation = C2W 3×3
            position = np.array(cam_data["position"], dtype=np.float64)
            rotation = np.array(cam_data["rotation"], dtype=np.float64)

            fov_x = 2 * math.atan(width  / (2 * fx))
            fov_y = 2 * math.atan(height / (2 * fy))

            R_w2c = rotation.T
            t_w2c = -R_w2c @ position
            Rt = np.eye(4, dtype=np.float32)
            Rt[:3, :3] = R_w2c
            Rt[:3,  3] = t_w2c

            world_view_transform = torch.tensor(Rt).transpose(0, 1).cuda()
            projection_matrix    = getProjectionMatrix(znear=znear, zfar=zfar,
                                                       fovX=fov_x, fovY=fov_y).transpose(0, 1).cuda()
            full_proj_transform  = (world_view_transform.unsqueeze(0)
                                    .bmm(projection_matrix.unsqueeze(0))).squeeze(0)

            mini_cam = MiniCam(width, height, fov_y, fov_x, znear, zfar,
                               world_view_transform, full_proj_transform)

            with torch.no_grad():
                render_pkg = render(mini_cam, self.gaussians, self.pipe, self.background,
                                    scaling_modifier=1.0, use_trained_exp=False, separate_sh=False)

            vis_idx = render_pkg["visibility_filter"].squeeze(1)   # (K,) int64
            view_counts[vis_idx] += 1

            # --- angular-entropy accumulation ---
            # Viewing direction: from Gaussian toward the camera (unit vector)
            cam_pos   = torch.tensor(position, dtype=torch.float32, device="cuda")
            view_dirs = cam_pos.unsqueeze(0) - gauss_xyz[vis_idx]          # (K, 3)
            norms     = view_dirs.norm(dim=1, keepdim=True).clamp(min=1e-8)
            view_dirs = view_dirs / norms                                   # (K, 3)

            # Spherical coordinates: elevation θ ∈ [0,π], azimuth φ ∈ [-π,π]
            theta  = torch.acos(view_dirs[:, 2].clamp(-1.0, 1.0))
            phi    = torch.atan2(view_dirs[:, 1], view_dirs[:, 0])

            az_idx  = ((phi + math.pi) / (2 * math.pi) * N_AZ).long().clamp(0, N_AZ - 1)
            el_idx  = (theta / math.pi * N_EL).long().clamp(0, N_EL - 1)
            bin_idx = az_idx * N_EL + el_idx                              # (K,)

            # bin_counts[vis_idx[k], bin_idx[k]] += 1  (pure GPU scatter)
            flat_idx = vis_idx * N_BINS + bin_idx
            bin_counts.view(-1).scatter_add_(0, flat_idx,
                                             torch.ones(len(flat_idx), device="cuda"))

            if (i + 1) % log_every == 0 or (i + 1) == n_cams:
                print(f"  [{i + 1:>{len(str(n_cams))}}/{n_cams}]  {100 * (i + 1) / n_cams:5.1f}%")

        # --- entropy: H = -Σ p_i log(p_i) ---
        total   = bin_counts.sum(dim=1, keepdim=True).clamp(min=1.0)
        p       = bin_counts / total
        log_p   = torch.where(p > 0, torch.log(p), torch.zeros_like(p))
        entropy = -(p * log_p).sum(dim=1)   # (N,) in nats

        print(f"Done.  counts  min={int(view_counts.min())}  "
              f"max={int(view_counts.max())}  mean={view_counts.mean():.1f}")
        print(f"       entropy min={entropy.min():.3f}  "
              f"max={entropy.max():.3f}  mean={entropy.mean():.3f}  "
              f"(max possible: log({N_BINS})={max_entropy():.3f})")
        self.n_training_cameras = n_cams

        torch.cuda.empty_cache()
        return view_counts, entropy

    @classmethod
    def from_gaussians(cls, dataset, pipe, gaussians, separate_sh, mode: ViewerMode):
        viewer = cls(mode)
        viewer.dataset = dataset
        viewer.pipe = pipe
        viewer.gaussians = gaussians
        viewer.separate_sh = separate_sh
        viewer.background = torch.tensor([0,0,0], dtype=torch.float32, device="cuda")
        viewer.view_counts    = None   # no cameras.json available in this path
        viewer.view_colors    = None
        viewer.angular_entropy = None
        viewer.entropy_colors  = None
        return viewer

    def create_widgets(self):
        self.camera = FPSCamera(self.mode, 1297, 840, 47, 0.001, 100)
        self.point_view = TorchImage(self.mode)
        self.ellipsoid_viewer = EllipsoidViewer(self.mode)
        self.monitor = PerformanceMonitor(self.mode, ["Render"], add_other=False)

        # Render modes
        self.render_modes = ["Splats", "Ellipsoids"]
        self.render_mode = 0

        # Colour mode within Splats (0 = radiance field, 1 = view count)
        self.splat_color_mode = 0

        # Threshold coloring within View Count mode
        self.use_threshold = False
        self.threshold_n = 0
        self.threshold_color = (1.0, 0.0, 0.0)

        # view_counts / view_colors are pre-computed before create_widgets is called.
        # Fall back to None for CLIENT mode where neither from_ply nor from_gaussians ran.
        if not hasattr(self, "view_counts"):
            self.view_counts = None
        if not hasattr(self, "view_colors"):
            self.view_colors = None
        if not hasattr(self, "angular_entropy"):
            self.angular_entropy = None
        if not hasattr(self, "entropy_colors"):
            self.entropy_colors = None

        # Pre-bake 64 viridis segment colours for the GUI colourbar (IM_COL32 ABGR packing)
        from matplotlib import colormaps as _cm
        _viridis = _cm["viridis"]
        _n = 64
        self._colorbar_cols = [
            (255 << 24) | (int(b * 255) << 16) | (int(g * 255) << 8) | int(r * 255)
            for r, g, b, _ in [_viridis(k / (_n - 1)) for k in range(_n)]
        ]

        # Render settings
        self.scaling_modifier = 1.0

    def _show_colorbar(self, lo_label, hi_label, width=220, height=12):
        """Draw a horizontal viridis colourbar with left / right axis labels."""
        dl    = imgui.get_window_draw_list()
        p     = imgui.get_cursor_screen_pos()
        n     = len(self._colorbar_cols)
        seg_w = width / n
        for k, col in enumerate(self._colorbar_cols):
            dl.add_rect_filled(
                (p.x + k * seg_w,       p.y),
                (p.x + (k + 1) * seg_w, p.y + height),
                col,
            )
        imgui.dummy((width, height))
        # Labels: lo left-aligned, hi right-aligned to the bar width
        x0 = imgui.get_cursor_pos().x
        imgui.text(lo_label)
        imgui.same_line()
        imgui.set_cursor_pos_x(x0 + width - imgui.calc_text_size(hi_label).x)
        imgui.text(hi_label)

    def step(self):
        camera = self.camera
        world_to_view = torch.from_numpy(camera.to_camera).cuda().transpose(0, 1)
        full_proj_transform = torch.from_numpy(camera.full_projection).cuda().transpose(0, 1)
        camera = MiniCam(camera.res_x, camera.res_y, camera.fov_y, camera.fov_x, camera.z_near, camera.z_far, world_to_view, full_proj_transform)

        if self.ellipsoid_viewer.num_gaussians is None:
            self.ellipsoid_viewer.upload(
                self.gaussians.get_xyz.detach().cpu().numpy(),
                self.gaussians.get_rotation.detach().cpu().numpy(),
                self.gaussians.get_scaling.detach().cpu().numpy(),
                self.gaussians.get_opacity.detach().cpu().numpy(),
                self.gaussians.get_features_dc.detach().cpu().numpy()
            )

        if self.render_mode == 0:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()

            # Pre-baked GPU tensors — zero per-frame overhead unless threshold is active
            if self.splat_color_mode == 1 and self.view_colors is not None:
                if self.use_threshold and self.view_counts is not None:
                    override_color = self.view_colors.clone()
                    mask = self.view_counts < self.threshold_n
                    tc = self.threshold_color
                    override_color[mask] = torch.tensor([tc[0], tc[1], tc[2]], device="cuda")
                else:
                    override_color = self.view_colors
            elif self.splat_color_mode == 2 and self.entropy_colors is not None:
                override_color = self.entropy_colors
            else:
                override_color = None

            with torch.no_grad():
                with self.gaussian_lock:
                    render_pkg = render(camera, self.gaussians, self.pipe, self.background,
                                        scaling_modifier=self.scaling_modifier,
                                        use_trained_exp=self.dataset.train_test_exp,
                                        separate_sh=self.separate_sh,
                                        override_color=override_color)
                net_image = render_pkg["render"].permute(1, 2, 0)
            end.record()
            end.synchronize()

            self.point_view.step(net_image)
            render_time = start.elapsed_time(end)
        if self.render_mode == 1:
            self.ellipsoid_viewer.step(self.camera)
            render_time = glGetQueryObjectuiv(self.ellipsoid_viewer.query, GL_QUERY_RESULT) / 1e6

        self.monitor.step([render_time])

    def show_gui(self):
        with imgui_ctx.begin(f"Point View Settings"):
            _, self.render_mode = imgui.list_box("Render Mode", self.render_mode, self.render_modes)

            imgui.separator_text("Render Settings")
            if self.render_mode == 0:
                _, self.scaling_modifier = imgui.drag_float("Scaling Factor", self.scaling_modifier, v_min=0, v_max=10, v_speed=0.01)
                color_options = ["Radiance Field", "View Count", "Angular Entropy"]
                _, self.splat_color_mode = imgui.combo("Color Mode", self.splat_color_mode, color_options)
                if self.splat_color_mode == 1:
                    if self.view_counts is not None:
                        n_cams = getattr(self, "n_training_cameras", "?")
                        imgui.text(f"Training cameras:        {n_cams}")
                        imgui.text(f"Max views per Gaussian:  {int(self.view_counts.max().item())}")
                        imgui.text(f"Mean views per Gaussian: {self.view_counts.mean().item():.1f}")
                        imgui.text(f"Unseen Gaussians:        {int((self.view_counts == 0).sum().item())}")
                        self._show_colorbar(
                            f"{int(self.view_counts.min().item())} views",
                            f"{int(self.view_counts.max().item())} views",
                        )
                        imgui.separator()
                        _, self.use_threshold = imgui.checkbox("Highlight Low-Visibility", self.use_threshold)
                        if self.use_threshold:
                            _, self.threshold_n = imgui.drag_int(
                                "Threshold N", self.threshold_n,
                                v_speed=1, v_min=0, v_max=int(self.view_counts.max().item()))
                            _, self.threshold_color = imgui.color_edit3("Highlight Color", self.threshold_color)
                    else:
                        imgui.text_colored((1, 0.4, 0, 1), "No training cameras found.")
                elif self.splat_color_mode == 2:
                    if self.angular_entropy is not None:
                        n_cams = getattr(self, "n_training_cameras", "?")
                        _max_H = max_entropy()
                        imgui.text(f"Training cameras:  {n_cams}")
                        imgui.text(f"Sphere bins:       {N_BINS}  ({N_AZ} az × {N_EL} el)")
                        imgui.text(f"Max H (scene):     {self.angular_entropy.max().item():.3f}  /  {_max_H:.3f}")
                        imgui.text(f"Mean H (scene):    {self.angular_entropy.mean().item():.3f}")
                        imgui.text(f"H=0 Gaussians:     {int((self.angular_entropy == 0).sum().item())}  (unseen or single-direction)")
                        self._show_colorbar("0 (1 dir.)", f"{_max_H:.2f} (uniform)")
                    else:
                        imgui.text_colored((1, 0.4, 0, 1), "No training cameras found.")
            if self.render_mode == 1:
                _, self.ellipsoid_viewer.scaling_modifier = imgui.drag_float("Scaling Factor", self.ellipsoid_viewer.scaling_modifier, v_min=0, v_max=10, v_speed=0.01)

                _, self.ellipsoid_viewer.render_floaters = imgui.checkbox("Render Floaters", self.ellipsoid_viewer.render_floaters)
                _, self.ellipsoid_viewer.limit = imgui.drag_float("Alpha Threshold", self.ellipsoid_viewer.limit, v_min=0, v_max=1, v_speed=0.01)

            imgui.separator_text("Camera Settings")
            self.camera.show_gui()

        with imgui_ctx.begin("Point View"):
            if self.render_mode == 0:
                self.point_view.show_gui()
            else:
                self.ellipsoid_viewer.show_gui()

            if imgui.is_item_hovered():
                self.camera.process_mouse_input()

            if imgui.is_item_focused() or imgui.is_item_hovered():
                self.camera.process_keyboard_input()

        with imgui_ctx.begin("Performance"):
            self.monitor.show_gui()

    def client_send(self):
        return None, {
            "scaling_modifier": self.scaling_modifier,
            "render_mode": self.render_mode,
            "splat_color_mode": self.splat_color_mode,
            "use_threshold": self.use_threshold,
            "threshold_n": self.threshold_n,
            "threshold_color": list(self.threshold_color),
        }

    def server_recv(self, _, text):
        self.scaling_modifier = text["scaling_modifier"]
        self.render_mode = text["render_mode"]
        self.splat_color_mode = text["splat_color_mode"]
        self.use_threshold = text["use_threshold"]
        self.threshold_n = text["threshold_n"]
        self.threshold_color = tuple(text["threshold_color"])

if __name__ == "__main__":
    parser = ArgumentParser()
    subparsers = parser.add_subparsers(title="mode", dest="mode", required=True)
    local = subparsers.add_parser("local")
    local.add_argument("model_path")
    local.add_argument("iter", type=int, default=7000)
    client = subparsers.add_parser("client")
    client.add_argument("--ip", default="localhost")
    client.add_argument("--port", type=int, default=6009)
    server = subparsers.add_parser("server")
    server.add_argument("model_path")
    server.add_argument("iter", type=int, default=7000)
    server.add_argument("--ip", default="localhost")
    server.add_argument("--port", type=int, default=6009)
    args = parser.parse_args()

    match args.mode:
        case "local":
            mode = ViewerMode.LOCAL
        case "client":
            mode = ViewerMode.CLIENT
        case "server":
            mode = ViewerMode.SERVER

    if mode is ViewerMode.CLIENT:
        viewer = GaussianViewer(mode)
    else:
        viewer = GaussianViewer.from_ply(args.model_path, args.iter, mode)

    viewer.run()
