"""More tabletop tasks: place on a plate, stack, sort by colour, push into a zone.

Each scene builds on TabletopPick (same table, cubes and cameras), adds flat coloured
zones where needed, decides what counts as success, and gives the scripted baseline a
plan in ``privileged()["plan"]``. Zones are visual only: cubes rest on the table inside them.
"""
from __future__ import annotations

import numpy as np

from ..core.registry import register
from .tabletop import COLORS, TabletopPick

ZONE_RGBA = {"plate": "0.92 0.92 0.92 1", "target": "0.95 0.85 0.2 0.8"}


class _ZoneTask(TabletopPick):
    """Cubes plus square zones on the table, all placed at random without overlap."""

    zones: dict[str, float] = {}           # name -> half size (m)

    def __init__(self, x_range=(0.35, 0.62), y_range=(-0.22, 0.22), min_spacing: float = 0.10,
                 **kw):
        super().__init__(x_range=x_range, y_range=y_range, min_spacing=min_spacing, **kw)
        self.zone_pos: dict[str, np.ndarray] = {}

    def _zone_rgba(self, name: str) -> str:
        if name in ZONE_RGBA:
            return ZONE_RGBA[name]
        r, g, b, _ = COLORS.get(name, "0.6 0.6 0.6 1").split()
        return f"{r} {g} {b} 0.35"

    def _extra_xml(self) -> str:
        return "\n".join(
            f'<body name="zone_{z}" pos="0.5 0 0.0005"><geom type="box" size="{h} {h} 0.0005" '
            f'rgba="{self._zone_rgba(z)}" contype="0" conaffinity="0"/></body>'
            for z, h in self.zones.items())

    def reset(self, sim, rng) -> None:
        placed: list[tuple[np.ndarray, float]] = []

        def spot(radius):
            for _ in range(200):
                p = np.array([rng.uniform(*self.xr), rng.uniform(*self.yr)])
                if all(np.linalg.norm(p - q) > radius + r + 0.02 for q, r in placed):
                    break
            placed.append((p, radius))
            return p

        for z, h in self.zones.items():
            p = spot(h * 1.2)
            self.zone_pos[z] = p
            bid = sim.model.body(f"zone_{z}").id
            sim.model.body_pos[bid][:2] = p
        self.start_xy = {}
        for c in self.cubes:
            p = spot(self.spacing / 2)
            self.start_xy[c] = p
            yaw = rng.uniform(-np.pi / 4, np.pi / 4)
            sim.set_free_body_pose(f"{c}_cube", [p[0], p[1], self.half],
                                   [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])

    # -- helpers
    def _cube(self, sim, c):
        return sim.body_pos(f"{c}_cube")

    def _resting(self, sim, c) -> bool:
        return bool(abs(self._cube(sim, c)[2] - self.half) < 0.006)

    def _inside(self, sim, c, zone) -> bool:
        d = np.abs(self._cube(sim, c)[:2] - self.zone_pos[zone])
        return bool(np.all(d < self.zones[zone] - self.half * 0.5))

    def _released(self, sim, c) -> bool:
        return all(np.linalg.norm(a.tcp_pose()[0] - self._cube(sim, c)) > 0.04 for a in sim.arms.values())

    def privileged(self, sim) -> dict:
        out = super().privileged(sim)
        out.update({f"zone_{z}_pos": [round(float(v), 4) for v in p] for z, p in self.zone_pos.items()})
        out["half"] = self.half
        out["plan"] = self.plan(sim)
        return out

    def plan(self, sim) -> list[dict]:
        return []

    def describe(self) -> str:
        zones = ", ".join(f"a {'white plate' if z == 'plate' else z + ' square zone'} "
                          f"({self.zones[z] * 200:.0f} cm)" for z in self.zones)
        return super().describe() + (f" On the table there is also {zones}." if zones else "")


@register("scene", "tabletop_place")
class TabletopPlace(_ZoneTask):
    """Put the target cube on the plate and let go."""

    zones = {"plate": 0.06}

    def __init__(self, target: str = "red", task: str | None = None, **kw):
        super().__init__(target=target, task=task or f"Put the {target} cube on the white plate.", **kw)

    def success(self, sim) -> bool:
        c = self.target
        return self._inside(sim, c, "plate") and self._resting(sim, c) and self._released(sim, c)

    def plan(self, sim):
        p = self.zone_pos["plate"]
        return [{"op": "pick_place", "obj": f"{self.target}_cube", "to": [p[0], p[1], self.half]}]


@register("scene", "tabletop_stack")
class TabletopStack(_ZoneTask):
    """Put the target cube on top of the base cube."""

    zones = {}

    def __init__(self, target: str = "red", base: str = "blue", distractors=None,
                 task: str | None = None, **kw):
        distractors = [base] + [d for d in (distractors or ["green"]) if d not in (base, target)]
        super().__init__(target=target, distractors=distractors,
                         task=task or f"Stack the {target} cube on top of the {base} cube.", **kw)
        self.base = base

    def success(self, sim) -> bool:
        top, bottom = self._cube(sim, self.target), self._cube(sim, self.base)
        return bool(np.linalg.norm(top[:2] - bottom[:2]) < self.half
                    and abs(top[2] - bottom[2] - 2 * self.half) < 0.008
                    and self._resting(sim, self.base) and self._released(sim, self.target))

    def plan(self, sim):
        b = self._cube(sim, self.base)
        return [{"op": "pick_place", "obj": f"{self.target}_cube",
                 "to": [b[0], b[1], 3 * self.half], "align_to": f"{self.base}_cube"}]


@register("scene", "tabletop_sort")
class TabletopSort(_ZoneTask):
    """Each cube into the zone of its own colour."""

    def __init__(self, colors: list[str] | None = None, task: str | None = None, **kw):
        colors = list(colors or ["red", "blue"])
        self.zones = {c: 0.06 for c in colors}
        super().__init__(target=colors[0], distractors=colors[1:],
                         task=task or "Sort the cubes: put each cube into the square zone of the same colour.",
                         **kw)

    def success(self, sim) -> bool:
        return all(self._inside(sim, c, c) and self._resting(sim, c) and self._released(sim, c)
                   for c in self.cubes)

    def plan(self, sim):
        return [{"op": "pick_place", "obj": f"{c}_cube",
                 "to": [self.zone_pos[c][0], self.zone_pos[c][1], self.half]}
                for c in self.cubes]


@register("scene", "tabletop_push")
class TabletopPush(_ZoneTask):
    """Push the target cube into the yellow zone without lifting it."""

    zones = {"target": 0.05}

    def __init__(self, target: str = "green", distractors=None, task: str | None = None, **kw):
        super().__init__(target=target, distractors=distractors if distractors is not None else ["red"],
                         task=task or f"Push the {target} cube into the yellow zone. Do not pick it up.",
                         **kw)

    def reset(self, sim, rng) -> None:
        super().reset(sim, rng)
        # keep the push short: zone 12-18 cm from the cube, roughly towards the middle of
        # the table so it stays reachable, clear of the other cubes
        # (body positions are not updated until the next forward pass: use the placed ones)
        c = self.start_xy[self.target]
        centre = np.array([sum(self.xr) / 2, sum(self.yr) / 2])
        base = np.arctan2(*(centre - c)[::-1]) if np.linalg.norm(centre - c) > 0.03 else 0.0
        best, best_clear = None, -1.0
        for _ in range(100):
            ang = base + rng.uniform(-np.pi / 3, np.pi / 3)
            z = c + rng.uniform(0.12, 0.18) * np.array([np.cos(ang), np.sin(ang)])
            clear = min([np.linalg.norm(z - self.start_xy[o]) for o in self.cubes
                         if o != self.target] or [1.0])
            if clear > best_clear:
                best, best_clear = z, clear
            if clear > 0.09:
                break
        z = best
        self.zone_pos["target"] = z
        sim.model.body_pos[sim.model.body("zone_target").id][:2] = z

    def success(self, sim) -> bool:
        return self._inside(sim, self.target, "target") and self._resting(sim, self.target)

    def plan(self, sim):
        z = self.zone_pos["target"]
        return [{"op": "push", "obj": f"{self.target}_cube", "to": [z[0], z[1]]}]
