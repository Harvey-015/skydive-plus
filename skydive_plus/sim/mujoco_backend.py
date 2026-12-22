from __future__ import annotations

import os
import sys

if "MUJOCO_GL" not in os.environ and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"   # headless Linux (e.g. a GPU server): render offscreen

import mujoco  # noqa: E402
import numpy as np  # noqa: E402


from .base import SimBackend  # noqa: E402



class MujocoBackend(SimBackend):
    """Composes arm + end effector + scene with MjSpec at load time, so any
    combination works without hand-written combined XML files."""

    def __init__(self, timestep: float = 0.002, integrator: str = "implicitfast",
                 impratio: float = 10.0, viewer: bool = False):
        self._dt = timestep
        self._integrator = integrator
        self._impratio = impratio
        self.want_viewer = viewer
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._viewer = None

    # ------------------------------------------------------------------ build
    def load(self, arm, end_effector, scene) -> None:
        self.arm, self.ee, self.scene = arm, end_effector, scene
        world = mujoco.MjSpec.from_string(scene.mjcf())
        world.option.timestep = self._dt
        world.option.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{self._integrator.upper()}")
        world.option.impratio = self._impratio

        arm_spec = mujoco.MjSpec.from_file(str(arm.path))
        if end_effector.mjcf:
            site = arm_spec.site(arm.attachment_site) if arm.attachment_site else None
            if site is None:
                raise ValueError(f"arm has no attachment site {arm.attachment_site!r}")
            ee_spec = mujoco.MjSpec.from_file(str(end_effector.path))
            ee_root = ee_spec.body(end_effector.root_body)
            ee_root.add_site(name="tcp", pos=end_effector.tcp_pos, size=[0.005] * 3,
                             rgba=[1, 0, 0, 0.5], group=4)
            self._add_gripper_camera(ee_root, "gripper", end_effector.tcp_pos)
            site.attach_body(ee_root, "ee/", "")
        else:
            # integrated gripper (e.g. PiPER) or bare flange: TCP lives on an arm body
            body = arm_spec.body(end_effector.tcp_body or arm.flange_body)
            body.add_site(name="ee/tcp", pos=end_effector.tcp_pos, size=[0.005] * 3, group=4)
            self._add_gripper_camera(body, "ee/gripper", end_effector.tcp_pos)
        self._ee_prefix = "arm/ee/" if end_effector.mjcf else "arm/"
        frame = world.worldbody.add_frame(pos=arm.base_pos, quat=arm.base_quat)
        frame.attach_body(arm_spec.body(arm.root_body), "arm/", "")

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # option conflicts: world settings win on purpose
            self.model = world.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model

        self._jnt = [m.joint(f"arm/{j}").id for j in arm.joints]
        self._qadr = np.array([m.jnt_qposadr[j] for j in self._jnt])
        self._dadr = np.array([m.jnt_dofadr[j] for j in self._jnt])
        self._act = np.array([m.actuator(f"arm/{a}").id for a in arm.actuators])
        self._ee_act = np.array([m.actuator(f"{self._ee_prefix}{a}").id for a in end_effector.actuators], dtype=int)
        self._tcp = m.site("arm/ee/tcp").id
        lo, hi = m.jnt_range[self._jnt].T
        self._lo, self._hi = lo.copy(), hi.copy()
        self._grip = 0.0
        self.camera_names = [m.camera(i).name.replace("arm/ee/gripper", "gripper") for i in range(m.ncam)]

    @staticmethod
    def _add_gripper_camera(body, name: str, tcp) -> None:
        """A camera that rides on the tool, beside the fingers, and looks at their tips."""
        offset = np.array([0.12, 0.0, -0.12])            # from the tips, in the tool frame
        back = offset / np.linalg.norm(offset)           # cameras look along their -z axis
        right = np.array([0.0, 1.0, 0.0])                # the fingers open left-right in the picture
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([right, np.cross(back, right), back]).ravel())
        body.add_camera(name=name, pos=np.asarray(tcp) + offset, quat=quat, fovy=65)

    def _camera(self, name: str) -> str:
        return "arm/ee/gripper" if name == "gripper" else name

    def reset(self, seed: int | None = None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._qadr] = self.arm.home_q
        self.data.ctrl[self._act] = self.arm.home_q
        self.set_gripper(0.0)
        self.scene.reset(self, np.random.default_rng(seed))
        mujoco.mj_forward(self.model, self.data)

    def step(self, n: int = 1) -> None:
        mujoco.mj_step(self.model, self.data, nstep=n)

    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def timestep(self) -> float:
        return float(self.model.opt.timestep)

    # ------------------------------------------------------------------ arm
    def arm_q(self):
        return self.data.qpos[self._qadr].copy()

    def arm_limits(self):
        return self._lo, self._hi

    def set_arm_targets(self, q):
        self.data.ctrl[self._act] = np.clip(q, self._lo, self._hi)

    def arm_targets(self):
        return self.data.ctrl[self._act].copy()

    def set_gripper(self, cmd: float) -> None:
        self._grip = float(np.clip(cmd, 0, 1))
        if len(self._ee_act):
            self.data.ctrl[self._ee_act] = self.ee.ctrl_for(self._grip)

    def gripper_cmd(self) -> float:
        return self._grip

    def tcp_pose(self):
        return self.data.site_xpos[self._tcp].copy(), self.data.site_xmat[self._tcp].reshape(3, 3).copy()

    def tcp_jacobian(self):
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jp, jr, self._tcp)
        return np.vstack([jp[:, self._dadr], jr[:, self._dadr]])

    # ------------------------------------------------------------------ world
    def render(self, camera: str, width: int, height: int) -> np.ndarray:
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height, width)
        r = self._renderers[key]
        r.update_scene(self.data, self._camera(camera))
        return r.render().copy()

    def project(self, camera, point, aspect):
        cam = self.model.camera(self._camera(camera)).id
        x, y, z = self.data.cam_xmat[cam].reshape(3, 3).T @ (np.asarray(point) - self.data.cam_xpos[cam])
        if z >= -1e-6:                       # cameras look along their -z axis
            return None
        half = np.tan(np.radians(self.model.cam_fovy[cam]) / 2)
        return float(0.5 + x / -z / (2 * half * aspect)), float(0.5 - y / -z / (2 * half))

    def body_pos(self, name: str):
        return self.data.body(name).xpos.copy()

    def set_free_body_pose(self, body: str, pos, quat=(1, 0, 0, 0)) -> None:
        jid = self.model.body(body).jntadr[0]
        adr = self.model.jnt_qposadr[jid]
        self.data.qpos[adr:adr + 3] = pos
        self.data.qpos[adr + 3:adr + 7] = quat

    def contact_force(self, bodies):
        ids = {self.model.body(f"{self._ee_prefix}{b}").id for b in bodies}
        total = 0.0
        f6 = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            if b1 in ids or b2 in ids:
                mujoco.mj_contactForce(self.model, self.data, i, f6)
                total += abs(f6[0])
        return total

    def launch_viewer(self):
        import mujoco.viewer
        self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        return self._viewer

    def sync_viewer(self):
        if self._viewer is not None:
            self._viewer.sync()

    def viewer_running(self) -> bool:
        return self._viewer is None or self._viewer.is_running()

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
        if self._viewer is not None:
            self._viewer.close()
