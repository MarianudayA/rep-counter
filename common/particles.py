"""A vectorised particle system and a glowing canvas to draw it on.

Everything is numpy arrays of shape (N, ...) rather than objects: fifteen
thousand particles as fifteen thousand Python objects would spend the entire
frame budget in the interpreter, while the same thing as six arrays is a
handful of vector operations.

The canvas keeps its own float buffer and fades it slowly each frame, so
particles leave trails and the image builds up over time instead of being
redrawn from nothing. That accumulation is what makes the output look like a
painting rather than a screensaver.
"""

from __future__ import annotations

import cv2
import numpy as np

TAU = 2.0 * np.pi


class FlowField:
    """A smoothly varying direction for every point in space, drifting in time.

    Real Perlin noise would be better and needs a dependency; a few summed
    sines at different scales give the same swirling character for a handful of
    array operations, and they are exactly reproducible.
    """

    def __init__(self, scale: float = 0.006, speed: float = 0.12, seed: int = 0):
        self.scale = scale
        self.speed = speed
        rng = np.random.default_rng(seed)
        self.phase = rng.uniform(0, TAU, size=6)

    def angle_at(self, pos: np.ndarray, t: float) -> np.ndarray:
        """Flow direction, in radians, for each (x, y) row of `pos`."""
        x = pos[:, 0] * self.scale
        y = pos[:, 1] * self.scale
        drift = t * self.speed
        field = (np.sin(x + self.phase[0] + drift)
                 + np.sin(y * 1.3 + self.phase[1] - drift * 0.7)
                 + 0.5 * np.sin((x + y) * 2.1 + self.phase[2] + drift * 1.3)
                 + 0.5 * np.sin((x - y) * 1.7 + self.phase[3] - drift))
        return field * np.pi


class ParticleField:
    """Positions, velocities, colours and lifetimes for N particles."""

    def __init__(self, count: int, width: int, height: int, seed: int = 0):
        self.count = count
        self.width = width
        self.height = height
        self.rng = np.random.default_rng(seed)

        self.pos = np.zeros((count, 2), dtype=np.float32)
        self.vel = np.zeros((count, 2), dtype=np.float32)
        self.color = np.zeros((count, 3), dtype=np.float32)   # BGR, 0..1
        self.life = np.zeros(count, dtype=np.float32)          # seconds remaining
        self.max_life = np.ones(count, dtype=np.float32)
        self.size = np.ones(count, dtype=np.float32)
        self.scatter(everything=True)

    # -- spawning --------------------------------------------------------
    def scatter(self, everything: bool = False) -> None:
        """Spread particles randomly over the frame."""
        mask = np.ones(self.count, bool) if everything else self.dead
        n = int(mask.sum())
        if not n:
            return
        self.pos[mask] = self.rng.uniform(
            [0, 0], [self.width, self.height], size=(n, 2)).astype(np.float32)
        self.vel[mask] = 0.0
        self.life[mask] = self.rng.uniform(0.5, 3.0, size=n).astype(np.float32)
        self.max_life[mask] = self.life[mask]

    @property
    def dead(self) -> np.ndarray:
        return self.life <= 0

    def emit(self, origin, count: int, spread: float = 20.0, speed: float = 60.0,
             color=(1.0, 1.0, 1.0), life: float = 2.0, size: float = 1.0) -> int:
        """Respawn up to `count` dead particles at `origin`.

        Recycling dead particles instead of growing a list keeps the arrays a
        fixed size, so the frame cost never depends on how long the app has
        been running.
        """
        available = np.flatnonzero(self.dead)
        if available.size == 0:
            return 0
        chosen = available[:count]
        n = chosen.size

        angle = self.rng.uniform(0, TAU, size=n)
        radius = self.rng.uniform(0, spread, size=n)
        offset = np.stack([np.cos(angle) * radius, np.sin(angle) * radius], axis=1)
        self.pos[chosen] = np.asarray(origin, dtype=np.float32) + offset

        launch = self.rng.uniform(0.3, 1.0, size=n)[:, None] * speed
        self.vel[chosen] = np.stack([np.cos(angle), np.sin(angle)], axis=1) * launch
        self.color[chosen] = np.asarray(color, dtype=np.float32)
        self.life[chosen] = life * self.rng.uniform(0.6, 1.2, size=n)
        self.max_life[chosen] = self.life[chosen]
        self.size[chosen] = size
        return int(n)

    # -- forces ----------------------------------------------------------
    def attract(self, point, strength: float, radius: float = 400.0,
                swirl: float = 0.0) -> None:
        """Pull particles toward a point, optionally spinning them around it.

        The force is capped near the centre; without that, particles that get
        very close to the attractor see a near-infinite force and fly off.

        Dead particles are moved too. Skipping them would mean building a mask
        every call, which costs more than the arithmetic it avoids, and their
        velocity is overwritten by `emit` before they are ever drawn.
        """
        delta = np.asarray(point, dtype=np.float32) - self.pos
        distance = np.linalg.norm(delta, axis=1)
        within = distance < radius
        if not within.any():
            return
        safe = np.maximum(distance[within], 12.0)
        direction = delta[within] / safe[:, None]
        falloff = (1.0 - distance[within] / radius) ** 2
        self.vel[within] += direction * (strength * falloff)[:, None]

        if swirl:
            tangent = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
            self.vel[within] += tangent * (swirl * falloff)[:, None]

    def steer(self, point, radius: float, target_speed: float,
              mode: str = "in", rate: float = 0.15) -> None:
        """Blend velocity toward a target field around `point`.

        Adding force is the obvious way to push particles around and it has no
        ceiling: hold a strong attractor down for ten seconds and the field
        ends up as uniform high-speed dust. Steering toward a target velocity
        cannot exceed that target however long it is held, and because the
        target shrinks to zero at the centre, particles arrive and settle
        instead of slingshotting past.

        `mode` is "in", "out" or "around".
        """
        delta = np.asarray(point, dtype=np.float32) - self.pos
        distance = np.linalg.norm(delta, axis=1)
        within = distance < radius
        if not within.any():
            return

        direction = delta[within] / np.maximum(distance[within], 1e-3)[:, None]
        if mode == "out":
            direction = -direction
        elif mode == "around":
            direction = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
        elif mode != "in":
            raise ValueError(f"unknown steer mode {mode!r}")

        falloff = 1.0 - distance[within] / radius
        target = direction * (target_speed * falloff)[:, None]
        self.vel[within] += (target - self.vel[within]) * (rate * falloff)[:, None]

    def damp_near(self, point, radius: float, factor: float) -> None:
        """Bleed speed from particles near a point.

        Attraction alone never gathers anything: particles fall in, overshoot
        and orbit. Removing energy is what turns a pull into a cluster.
        """
        delta = np.asarray(point, dtype=np.float32) - self.pos
        within = np.linalg.norm(delta, axis=1) < radius
        if within.any():
            self.vel[within] *= float(np.clip(factor, 0.0, 1.0))

    def follow_flow(self, field: FlowField, t: float, strength: float) -> None:
        angle = field.angle_at(self.pos, t)
        self.vel += np.stack([np.cos(angle), np.sin(angle)], axis=1) * strength

    def push(self, accel) -> None:
        self.vel += np.asarray(accel, dtype=np.float32)

    # -- integration -----------------------------------------------------
    def step(self, dt: float, drag: float = 0.94, max_speed: float = 900.0,
             bounds: str = "wrap") -> None:
        """Advance the simulation.

        `bounds` decides what the frame edge means: "wrap" teleports across,
        "kill" ends the particle's life (right for brushes that spray outward),
        and "free" lets it drift off unharmed, for simulations that keep a
        fixed population and pull it back with their own forces.
        """
        self.vel *= drag
        speed = np.linalg.norm(self.vel, axis=1)
        hot = speed > max_speed
        if hot.any():
            self.vel[hot] *= (max_speed / speed[hot])[:, None]

        self.pos += self.vel * dt
        self.life -= dt

        if bounds == "wrap":
            self.pos[:, 0] %= self.width
            self.pos[:, 1] %= self.height
        elif bounds == "kill":
            outside = ((self.pos[:, 0] < 0) | (self.pos[:, 0] >= self.width)
                       | (self.pos[:, 1] < 0) | (self.pos[:, 1] >= self.height))
            self.life[outside] = 0.0
        elif bounds != "free":
            raise ValueError(f"unknown bounds {bounds!r}")

    def contain(self, margin: float = 40.0, strength: float = 240.0) -> None:
        """Spring particles back toward the frame instead of losing them.

        A hard boundary makes particles pile up along the edge in a visible
        line; a spring that only acts outside the margin turns the edge into
        something they drift back from.
        """
        low, high = margin, np.array([self.width, self.height]) - margin
        past_low = np.minimum(self.pos - low, 0.0)
        past_high = np.maximum(self.pos - high, 0.0)
        self.vel -= (past_low + past_high) * (strength / max(margin, 1.0))

    @property
    def alive(self) -> np.ndarray:
        return self.life > 0

    @property
    def alive_count(self) -> int:
        return int(self.alive.sum())

    def fade(self) -> np.ndarray:
        """Brightness from 1 at birth to 0 at death."""
        return np.clip(self.life / np.maximum(self.max_life, 1e-6), 0.0, 1.0)


class GlowCanvas:
    """A float accumulation buffer with decay, additive splats and bloom.

    The buffer is kept at a fraction of the display size. Tone-mapping a 720p
    float image costs about 19 ms -- most of a frame -- and the work scales with
    pixel count, so accumulating at half resolution and upscaling at the end is
    four times cheaper. Nothing is lost: this draws soft glowing light, which is
    exactly the kind of image that survives being scaled up.
    """

    def __init__(self, width: int, height: int, decay: float = 0.955,
                 scale: int = 2):
        self.width = width
        self.height = height
        self.scale = max(1, int(scale))
        self.decay = decay
        self.inner_w = max(1, width // self.scale)
        self.inner_h = max(1, height // self.scale)
        self.buffer = np.zeros((self.inner_h, self.inner_w, 3), dtype=np.float32)

    def clear(self) -> None:
        self.buffer[:] = 0.0

    def fade(self, decay: float | None = None) -> None:
        self.buffer *= self.decay if decay is None else decay

    def splat(self, pos: np.ndarray, color: np.ndarray, intensity=None) -> int:
        """Add light at each position. Returns how many landed on the canvas."""
        if pos.size == 0:
            return 0
        xi = (pos[:, 0] / self.scale).astype(np.int32)
        yi = (pos[:, 1] / self.scale).astype(np.int32)
        inside = (xi >= 0) & (xi < self.inner_w) & (yi >= 0) & (yi < self.inner_h)
        if not inside.any():
            return 0

        contribution = color[inside]
        if intensity is not None:
            contribution = contribution * np.asarray(intensity)[inside][:, None]
        # np.add.at is the unbuffered form: several particles landing on the
        # same pixel must sum, which plain fancy-index assignment would not do.
        np.add.at(self.buffer, (yi[inside], xi[inside]), contribution)
        return int(inside.sum())

    def render(self, bloom: float = 0.6, exposure: float = 1.0) -> np.ndarray:
        """Tone-map to a full-size 8-bit image, bright parts blooming."""
        image = self.buffer if exposure == 1.0 else self.buffer * exposure
        if bloom > 0:
            small = cv2.resize(image, (self.inner_w // 3, self.inner_h // 3),
                               interpolation=cv2.INTER_LINEAR)
            small = cv2.GaussianBlur(small, (0, 0), 4)
            glow = cv2.resize(small, (self.inner_w, self.inner_h),
                              interpolation=cv2.INTER_LINEAR)
            image = cv2.addWeighted(image, 1.0, glow, bloom, 0.0)

        # x/(1+x) rolls off to white smoothly, like 1-exp(-x) but without the
        # exponential, which alone cost more than everything else here.
        tone = cv2.divide(image, image + 1.0)
        out = cv2.convertScaleAbs(tone, alpha=255.0)
        if self.scale != 1:
            out = cv2.resize(out, (self.width, self.height),
                             interpolation=cv2.INTER_LINEAR)
        return out
