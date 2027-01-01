from __future__ import annotations

import itertools
import os
import sys

if "MUJOCO_GL" not in os.environ and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"   # headless Linux (e.g. a GPU server): render offscreen

import mujoco  # noqa: E402
import numpy as np  # noqa: E402


from .base import SimBackend  # noqa: E402


class _ArmHandle:
    """One arm with its tool inside the compiled model: the arm part of the SimBackend API."""

    def __init__(self, model, data, prefix: str, arm, ee):
        self.model, self.data, self.arm, self.ee = model, data, arm, ee
        m = model
        self._jnt = [m.joint(f"{prefix}{j}").id for j in arm.joints]
        self._qadr = np.array([m.jnt_qposadr[j] for j in self._jnt])
        self._dadr = np.array([m.jnt_dofadr[j] for j in self._jnt])
        self._act = np.array([m.actuator(f"{prefix}{a}").id for a in arm.actuators])
        self._ee_prefix = f"{prefix}ee/" if ee.mjcf else prefix
        self._ee_act = np.array([m.actuator(f"{self._ee_prefix}{a}").id for a in ee.actuators], dtype=int)
        self._tcp = m.site(f"{prefix}ee/tcp").id
        lo, hi = m.jnt_range[self._jnt].T
        self._lo, self._hi = lo.copy(), hi.copy()
        self._grip = 0.0
        self.geoms = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
                      and m.body(m.geom_bodyid[g]).name.startswith(prefix)]

    def set_q(self, q) -> None:
        """Put the joints there at once, without moving."""
        self.data.qpos[self._qadr] = q
        self.data.ctrl[self._act] = q

    def go_home(self) -> None:
        self.set_q(self.arm.home_q)
        for joint, q in self.ee.open_q.items():
            self.data.joint(f"{self._ee_prefix}{joint}").qpos = q
        self.set_gripper(0.0)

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

    def touches(self, body: str) -> bool:
        fingers = {self.model.body(f"{self._ee_prefix}{b}").id for b in self.ee.contact_bodies}
        other = self.model.body(body).id
        for c in self.data.contact:
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if (b1 in fingers and b2 == other) or (b2 in fingers and b1 == other):
                return True
        return False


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

        # name -> (prefix in the compiled model, arm, tool); a single arm has no name
        members = {"": ("arm/", arm, end_effector)}
        if hasattr(arm, "arms"):
            members = {n: (f"arm_{n}/", a, end_effector.for_arm(n)) for n, a in arm.arms.items()}
        self._cams = {}
        for name, (prefix, a, ee) in members.items():
            cam = self._attach(world, prefix, a, ee)
            self._cams[f"gripper_{name}" if name else "gripper"] = cam

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # option conflicts: world settings win on purpose
            self.model = world.compile()
        self.data = mujoco.MjData(self.model)
        self._arms = {n: _ArmHandle(self.model, self.data, *member) for n, member in members.items()}
        shown = {full: name for name, full in self._cams.items()}
        names = [self.model.camera(i).name for i in range(self.model.ncam)]
        self.camera_names = [shown.get(n, n) for n in names]

    def _attach(self, world, prefix: str, arm, end_effector) -> str:
        """Add one arm with its tool to the world; returns the full name of its wrist camera."""
        arm_spec = mujoco.MjSpec.from_file(str(arm.path))
        if end_effector.mjcf:
            site = arm_spec.site(arm.attachment_site) if arm.attachment_site else None
            if site is None:
                raise ValueError(f"arm has no attachment site {arm.attachment_site!r}")
            spec = mujoco.MjSpec.from_file(str(end_effector.path))
            body, own = spec.body(end_effector.root_body), ""
        else:
            # integrated gripper (e.g. PiPER) or bare flange: TCP lives on an arm body
            spec, site, own = arm_spec, None, "ee/"
            body = arm_spec.body(end_effector.tcp_body or arm.flange_body)
        body.add_site(name=f"{own}tcp", pos=end_effector.tcp_pos, quat=end_effector.tcp_quat,
                      size=[0.005] * 3, rgba=[1, 0, 0, 0.5], group=4)
        if end_effector.camera:
            cam = spec.camera(end_effector.camera)
            if cam is None:
                raise ValueError(f"end effector has no camera {end_effector.camera!r}")
            # keep the vertical field of view but drop the sensor's shape, so that a picture
            # of any width:height is not stretched
            cam.fovy = float(np.degrees(2 * np.arctan(cam.sensor_size[1] / 2 / cam.focal_length[1]))
                             if cam.sensor_size[1] > 0 else cam.fovy)
            cam.sensor_size, cam.focal_length = [0, 0], [0, 0]
            cam_name = end_effector.camera
        else:
            cam_name = f"{own}gripper"
            self._add_gripper_camera(body, cam_name, end_effector.tcp_pos)
        if site is not None:
            site.attach_body(body, "ee/", "")
            cam_name = f"ee/{cam_name}"
        frame = world.worldbody.add_frame(pos=arm.base_pos, quat=arm.base_quat)
        frame.attach_body(arm_spec.body(arm.root_body), prefix, "")
        return prefix + cam_name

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
        return self._cams.get(name, name)

    def reset(self, seed: int | None = None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        for a in self._arms.values():
            a.go_home()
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
    @property
    def arms(self):
        return self._arms

    @property
    def _first(self) -> _ArmHandle:
        return next(iter(self._arms.values()))

    def arm_q(self):
        return self._first.arm_q()

    def arm_limits(self):
        return self._first.arm_limits()

    def set_arm_targets(self, q):
        self._first.set_arm_targets(q)

    def arm_targets(self):
        return self._first.arm_targets()

    def set_gripper(self, cmd: float) -> None:
        self._first.set_gripper(cmd)

    def gripper_cmd(self) -> float:
        return self._first.gripper_cmd()

    def tcp_pose(self):
        return self._first.tcp_pose()

    def tcp_jacobian(self):
        return self._first.tcp_jacobian()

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

    def camera_view(self, camera):
        cam = self.model.camera(self._camera(camera)).id
        return (self.data.cam_xpos[cam].copy(), self.data.cam_xmat[cam].reshape(3, 3).copy(),
                float(self.model.cam_fovy[cam]))

    def body_pos(self, name: str):
        return self.data.body(name).xpos.copy()

    def set_free_body_pose(self, body: str, pos, quat=(1, 0, 0, 0)) -> None:
        jid = self.model.body(body).jntadr[0]
        adr = self.model.jnt_qposadr[jid]
        self.data.qpos[adr:adr + 3] = pos
        self.data.qpos[adr + 3:adr + 7] = quat

    def contact_force(self, bodies):
        return self._first.contact_force(bodies)

    def touches(self, body):
        return self._first.touches(body)

    def arm_distance(self, limit):
        best = limit
        for a, b in itertools.combinations(self._arms.values(), 2):
            for g in a.geoms:
                for h in b.geoms:
                    apart = np.linalg.norm(self.data.geom_xpos[g] - self.data.geom_xpos[h])
                    if apart - self.model.geom_rbound[g] - self.model.geom_rbound[h] < best:
                        best = min(best, mujoco.mj_geomDistance(self.model, self.data, g, h, best, None))
        return float(best)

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
