"""Spawn / sensor / traffic helpers for the CARLA RL environment.

These wrap the CARLA 0.9.x actor API so carla_env.py stays readable.
All functions take a `carla.World` (or `carla.Client` for the traffic manager)
and return the actors they created, so the env can clean them up on reset/close.
"""
from __future__ import annotations

import random
import queue
from typing import Any

try:
    import carla  # type: ignore
except ImportError:  # carla only exists inside the venv after setup.sh
    carla = None  # type: ignore


# ---------------------------------------------------------------------------
# Ego + traffic vehicles
# ---------------------------------------------------------------------------
VEHICLE_BLUEPRINTS = [
    "vehicle.tesla.model3",
    "vehicle.audi.a2",
    "vehicle.toyota.prius",
    "vehicle.nissan.micra",
    "vehicle.lincoln.mkz_2017",
    "vehicle.volkswagen.t2",
]


def spawn_ego(world: "carla.World", spawn_point_index: int | None = None) -> "carla.Actor":
    """Spawn the hero vehicle at a deterministic-ish spawn point."""
    bps = world.get_blueprint_library()
    bp = bps.find("vehicle.tesla.model3")
    bp.set_attribute("role_name", "hero")

    spawn_points = world.get_map().get_spawn_points()
    idx = spawn_point_index if spawn_point_index is not None else 0
    idx = idx % len(spawn_points)
    ego = world.spawn_actor(bp, spawn_points[idx])
    return ego


def _near_route_indices(
    spawn_points: list, route_tfs: list | None, radius: float, rng: "random.Random",
    min_pool: int = 12,
) -> list:
    """Shuffled spawn-point indices (excl. index 0 = ego) clustered near the route.

    Used as the FALLBACK when we can't spawn directly on the route. If
    `route_tfs` is empty/None, returns ALL indices shuffled (legacy map-wide).
    Otherwise keeps only spawn points within `radius` m of ANY route waypoint.
    Subsamples route_tfs to <=200 pts first. Falls back to all indices if too
    few are near the route."""
    all_idx = list(range(1, len(spawn_points)))
    if not route_tfs:
        rng.shuffle(all_idx)
        return all_idx
    if len(route_tfs) > 200:
        step = max(1, len(route_tfs) // 200)
        sample = route_tfs[::step]
    else:
        sample = route_tfs
    r2 = radius * radius
    near = []
    for i in all_idx:
        sp = spawn_points[i].location
        for tf in sample:
            rl = tf.location
            dx = sp.x - rl.x
            dy = sp.y - rl.y
            if dx * dx + dy * dy < r2:
                near.append(i)
                break
    if len(near) < min_pool:
        near = list(all_idx)
    rng.shuffle(near)
    return near


def _route_spawn_candidates(
    route_tfs: list, num: int, rng: "random.Random", skip_head: int = 15,
    spread: int = 0,
) -> list:
    """Sample `num` carla.Transform candidates spread along the route, skipping
    the first `skip_head` (near ego spawn -- avoids spawning a vehicle/prop ON
    the ego). Returns shuffled candidate transforms. `spread` overrides the
    stride (default = route_len/num so candidates span the whole route)."""
    n = len(route_tfs)
    if n <= skip_head:
        return []
    avail = route_tfs[skip_head:]
    if spread <= 0:
        spread = max(1, len(avail) // max(1, num))
    cands = list(avail[::spread])
    rng.shuffle(cands)
    return cands


def spawn_vehicles(
    world: "carla.World", tm: "carla.Client", num: int, port: int = 8000, rng: random.Random | None = None,
    route_tfs: list | None = None, route_spawn_radius: float = 30.0,
) -> list:
    """Spawn `num` NPC vehicles under TrafficManager control (sync mode aware).

    If `route_tfs` is provided (list of carla.Transform along the planned A->B
    route), vehicles are spawned DIRECTLY ON the route path (the road the ego
    drives), spread along it + skipping the first ~15 wps (near ego spawn), so
    the ego actually MEETS them -- not at nearby spawn points which on a tiled
    Large Map sit on cross-streets the ego never enters (120 vehicles across
    10422 spawn points = ~1/km^2 = ghost town; even route-near spawn points
    proved to be on parallel roads, giving 0 vehicles within 500m of ego).
    Half are faced oncoming (yaw+180) for visible head-on traffic. Falls back
    to map-wide spawn points if no route given."""
    rng = rng or random
    bps = world.get_blueprint_library()
    car_bps = [b for b in bps.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]

    actors: list = []
    on_route = 0
    if route_tfs:
        cands = _route_spawn_candidates(route_tfs, num, rng, skip_head=15)
        for tf in cands:
            if len(actors) >= num:
                break
            bp = rng.choice(car_bps)
            # ~half oncoming (flip yaw 180) for visible head-on traffic
            yaw = (tf.rotation.yaw + 180.0) if rng.random() < 0.5 else tf.rotation.yaw
            ntf = carla.Transform(tf.location, carla.Rotation(yaw=yaw))
            try:
                veh = world.try_spawn_actor(bp, ntf)
            except RuntimeError:
                veh = None
            if veh is None:
                continue
            veh.set_autopilot(True, port)
            actors.append(veh)
            on_route += 1

    # fallback / top-up: if route too short or route-spawn didn't yield enough,
    # fill the rest from spawn points near the route (or map-wide).
    if len(actors) < num:
        spawn_points = world.get_map().get_spawn_points()
        free = _near_route_indices(spawn_points, route_tfs, route_spawn_radius, rng)
        while len(actors) < num and free:
            loc = spawn_points[free.pop()]
            bp = rng.choice(car_bps)
            try:
                veh = world.try_spawn_actor(bp, loc)
            except RuntimeError:
                veh = None
            if veh is None:
                continue
            veh.set_autopilot(True, port)
            actors.append(veh)

    print(f"[spawn] vehicles: requested={num} spawned={len(actors)}"
          + (f" (on-route={on_route} +fallback={len(actors)-on_route})" if route_tfs else " (map-wide)"))
    return actors


# ---------------------------------------------------------------------------
# Walkers (best-effort; guarded so the env still works if nav is unavailable)
# ---------------------------------------------------------------------------
def spawn_walkers(
    world: "carla.World",
    num: int,
    rng: random.Random | None = None,
    ai_controller: bool = False,
    route_tfs: list | None = None,
    route_spawn_radius: float = 30.0,
) -> list:
    """Spawn pedestrians.

    By default spawns **physics-only (static) pedestrians** -- the walker actor
    with NO ``controller.ai.walker``. Reason: the AI walker controller needs a
    navigation mesh, and on some maps (notably Town03 in CARLA 0.9.16) the
    navmesh is broken so spawning/starting the controller SEGFAULTS the server
    (an uncatchable C++ crash that kills the whole process -- even a single
    walker). Static peds are still real collision obstacles the ego must avoid,
    which is what matters for learning pedestrian avoidance; they just don't
    walk. Set ``ai_controller=True`` only on maps known to have a working navmesh
    (e.g. Town01).

    Returns a list of walker actors (plain actors for static; (walker, controller)
    tuples for AI-controlled). ``destroy_actors`` handles both shapes.
    """
    rng = rng or random
    if num <= 0:
        return []

    bps = world.get_blueprint_library()
    walker_bps = bps.filter("walker.pedestrian.*")

    spawn_points = world.get_map().get_spawn_points()
    free = _near_route_indices(spawn_points, route_tfs, route_spawn_radius, rng)

    controller_bp = bps.find("controller.ai.walker") if ai_controller else None

    created: list = []
    n_near = len(free)
    for _ in range(num):
        if not free:
            break
        loc = spawn_points[free.pop()]
        try:
            walker_bp = rng.choice(walker_bps)
            walker = world.spawn_actor(walker_bp, loc)
            if ai_controller:
                controller = world.spawn_actor(
                    controller_bp, carla.Transform(), attach_to=walker
                )
                controller.start()
                target = world.get_random_location_from_navigation()
                if target is not None:
                    controller.go_to_location(target)
                controller.target_speed = 1.0 + rng.random()
                created.append((walker, controller))
            else:
                created.append(walker)
        except RuntimeError:
            continue
    print(f"[spawn] walkers: requested={num} pool_near_route={n_near}"
          + (f" (route-near-spawn, r={route_spawn_radius}m)" if route_tfs else " (map-wide)"))
    return created


# ---------------------------------------------------------------------------
# Random static obstacles (roadwork / debris / knocked objects in the road)
# ---------------------------------------------------------------------------
# Train the agent to SEE and AVOID unexpected lane obstructions -- cones,
# barriers, debris, a knocked-over object blocking part of a lane -- exactly
# the "errors in the road" the user wants the policy hardened against. These
# are STATIC physics props: the ray-cast lidar hits them (they appear in the
# BEV grid) and the collision sensor fires on contact, so the agent learns to
# read them from geometry and steer around them. CARLA has no "fallen tree"
# prop; we use roadwork/debris props (cones, barriers, trash, containers),
# which are functionally the same obstacle from the lidar's point of view.
_OBSTACLE_KEYWORDS = (
    "cone", "barrier", "construction", "debris", "trash", "garbage",
    "container", "roadwork", "fence", "warning", "tree", "log", "crate",
    "box", "dust", "sandbag", "hydrant",
)


def spawn_obstacles(
    world: "carla.World", num: int, rng: "random.Random | None" = None,
    route_tfs: list | None = None, route_spawn_radius: float = 30.0,
) -> list:
    """Spawn `num` static roadwork/debris props at lane positions.

    If `route_tfs` is given, props are placed DIRECTLY ON route waypoints
    (the road the ego drives), with a random ±1.5m lateral offset into the
    lane + a random yaw, spread along the route + skipping the first ~15 wps
    (near ego spawn). This GUARANTEES the ego meets them on its path -- the
    previous "spawn points near the route" approach proved to put props on
    cross-streets the ego never enters (0 props within 200m of ego on Town12).
    Falls back to spawn-point scatter if no route given."""
    rng = rng or random
    if num <= 0:
        return []
    bps = world.get_blueprint_library()
    prop_bps = list(bps.filter("static.prop.*"))
    if not prop_bps:
        return []
    # prefer roadwork/debris-looking props; fall back to any static prop
    preferred = [b for b in prop_bps
                 if any(k in b.id.lower() for k in _OBSTACLE_KEYWORDS)]
    pool = preferred or prop_bps

    actors: list = []
    on_route = 0
    if route_tfs:
        cands = _route_spawn_candidates(route_tfs, num, rng, skip_head=15)
        for tf in cands:
            if len(actors) >= num:
                break
            bp = rng.choice(pool)
            lat = rng.uniform(-1.5, 1.5)
            yaw = rng.uniform(0.0, 360.0)
            fwd = tf.rotation.get_forward_vector()
            right = carla.Vector3D(x=-fwd.y, y=fwd.x, z=0.0)  # type: ignore[attr-defined]
            loc = carla.Location(  # type: ignore[attr-defined]
                x=tf.location.x + right.x * lat,
                y=tf.location.y + right.y * lat,
                z=tf.location.z,
            )
            ntf = carla.Transform(loc, carla.Rotation(yaw=yaw))  # type: ignore[attr-defined]
            try:
                prop = world.try_spawn_actor(bp, ntf)
            except RuntimeError:
                prop = None
            if prop is not None:
                actors.append(prop)
                on_route += 1

    # fallback / top-up from spawn points near the route (or map-wide)
    if len(actors) < num:
        spawn_points = world.get_map().get_spawn_points()
        free = _near_route_indices(spawn_points, route_tfs, route_spawn_radius, rng)
        while len(actors) < num and free:
            sp = spawn_points[free.pop()]
            bp = rng.choice(pool)
            lat = rng.uniform(-1.5, 1.5)
            yaw = rng.uniform(0.0, 360.0)
            fwd = sp.rotation.get_forward_vector()
            right = carla.Vector3D(x=-fwd.y, y=fwd.x, z=0.0)  # type: ignore[attr-defined]
            loc = carla.Location(  # type: ignore[attr-defined]
                x=sp.location.x + right.x * lat,
                y=sp.location.y + right.y * lat,
                z=sp.location.z,
            )
            ntf = carla.Transform(loc, carla.Rotation(yaw=yaw))  # type: ignore[attr-defined]
            try:
                prop = world.try_spawn_actor(bp, ntf)
            except RuntimeError:
                prop = None
            if prop is not None:
                actors.append(prop)

    print(f"[spawn] obstacles: requested={num} spawned={len(actors)}"
          + (f" (on-route={on_route} +fallback={len(actors)-on_route})" if route_tfs else " (map-wide)"))
    return actors
    return actors


# ---------------------------------------------------------------------------
# Sensors
# ---------------------------------------------------------------------------
class SensorManager:
    """Holds per-sensor callback queues. Each sensor.listen(queue.put)."""

    def __init__(self) -> None:
        self.sensors: list = []
        self.queues: dict[str, queue.Queue] = {}

    def _make_queue(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        return q

    def add_rgb_camera(
        self, world: "carla.World", ego: "carla.Actor", width: int, height: int,
        fov: float = 90.0, name: str = "camera",
    ) -> queue.Queue:
        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(width))
        bp.set_attribute("image_size_y", str(height))
        bp.set_attribute("fov", str(fov))
        # front bumper cam
        tf = carla.Transform(carla.Location(x=2.0, z=1.4), carla.Rotation(pitch=0.0))  # type: ignore[attr-defined]
        cam = world.spawn_actor(bp, tf, attach_to=ego)
        q = self._make_queue()
        cam.listen(q.put)
        self.queues[name] = q
        self.sensors.append(cam)
        return q

    def add_semantic_camera(
        self, world: "carla.World", ego: "carla.Actor", width: int, height: int,
        fov: float = 90.0, name: str = "seg_cam",
    ) -> queue.Queue:
        """Semantic-segmentation camera (per-pixel object class). Same mount
        (x=2.0,z=1.4) + fov as the obs cam so it aligns 1:1 with the RGB feed.
        Used to synthesize a FAKE FLIR/thermal view for the Chrysler Level-4-
        candidate pitch (vehicles + pedestrians -> hot, road/sky -> cool), the
        standard sim 'cheat' for missing real thermal hardware."""
        bp = world.get_blueprint_library().find("sensor.camera.semantic_segmentation")
        bp.set_attribute("image_size_x", str(width))
        bp.set_attribute("image_size_y", str(height))
        bp.set_attribute("fov", str(fov))
        tf = carla.Transform(carla.Location(x=2.0, z=1.4), carla.Rotation(pitch=0.0))  # type: ignore[attr-defined]
        cam = world.spawn_actor(bp, tf, attach_to=ego)
        q = self._make_queue()
        cam.listen(q.put)
        self.queues[name] = q
        self.sensors.append(cam)
        return q

    def add_collision(self, world: "carla.World", ego: "carla.Actor") -> queue.Queue:
        bp = world.get_blueprint_library().find("sensor.other.collision")
        sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)  # type: ignore[attr-defined]
        q = self._make_queue()
        sensor.listen(q.put)
        self.queues["collision"] = q
        self.sensors.append(sensor)
        return q

    def add_lane_invasion(self, world: "carla.World", ego: "carla.Actor") -> queue.Queue:
        bp = world.get_blueprint_library().find("sensor.other.lane_invasion")
        sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)  # type: ignore[attr-defined]
        q = self._make_queue()
        sensor.listen(q.put)
        self.queues["lane_invasion"] = q
        self.sensors.append(sensor)
        return q

    def add_gnss(self, world: "carla.World", ego: "carla.Actor") -> queue.Queue:
        bp = world.get_blueprint_library().find("sensor.other.gnss")
        # GNSS noise attribute names vary across 0.9.x; zero-noise is non-essential,
        # so set them best-effort and ignore if the attribute doesn't exist.
        for attr in ("noise_lat_std", "noise_lon_std", "noise_alt_std",
                     "noise_lat_stddev", "noise_lon_stddev", "noise_alt_stddev"):
            try:
                bp.set_attribute(attr, "0.0")
            except (RuntimeError, IndexError):
                pass
        sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)  # type: ignore[attr-defined]
        q = self._make_queue()
        sensor.listen(q.put)
        self.queues["gnss"] = q
        self.sensors.append(sensor)
        return q

    def add_imu(self, world: "carla.World", ego: "carla.Actor") -> queue.Queue:
        bp = world.get_blueprint_library().find("sensor.other.imu")
        sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)  # type: ignore[attr-defined]
        q = self._make_queue()
        sensor.listen(q.put)
        self.queues["imu"] = q
        self.sensors.append(sensor)
        return q

    def add_lidar(
        self, world: "carla.World", ego: "carla.Actor",
        channels: int = 64, range_m: float = 50.0,
        points_per_second: int = 100_000, rotation_freq: float = 10.0,
        upper_fov: float = 10.0, lower_fov: float = -30.0,
    ) -> queue.Queue:
        """Attach a ray-cast LiDAR to the ego (roof mount, z=1.4 m).

        64 channels / 100k pts/s (densified 2026-10-02 from 32ch/50k) -> ~2x
        channels + ~2x points per sweep, so the 96x96 BEV grid is resolved
        with finer occupancy (more dots per cell). SHAPE-SAFE: the grid
        resolution is unchanged so the 61M lidar-dominant checkpoint still
        loads; the denser BEV is a value-distribution shift the policy
        re-adapts to via RL (the lidar_cnn early layers still fire on the
        same geometry, just more points behind each cell).

        One scan per sync tick (the env drains the latest at each control step,
        i.e. the newest of `frame_skip` sweeps). Returns points in the SENSOR
        local frame (x=forward, y=right, z=up) so the env can bin them into a
        BEV grid without a world-frame transform. Noise/dropoff zeroed for a
        clean geometric signal (domain randomization belongs per-episode, not
        per-scan, matching the camera renderer's philosophy).
        """
        bp = world.get_blueprint_library().find("sensor.lidar.ray_cast")
        bp.set_attribute("channels", str(channels))
        bp.set_attribute("range", str(range_m))
        bp.set_attribute("points_per_second", str(points_per_second))
        bp.set_attribute("rotation_frequency", str(rotation_freq))
        bp.set_attribute("upper_fov", str(upper_fov))
        bp.set_attribute("lower_fov", str(lower_fov))
        # best-effort: zero noise/dropoff (attribute names stable in 0.9.16,
        # but guard so an unsupported attr never breaks spawn).
        for attr, val in (("dropoff_general_rate", "0.0"),
                          ("dropoff_intensity", "0.0"),
                          ("dropoff_zero_intensity", "0.0"),
                          ("noise_stddev", "0.0")):
            try:
                bp.set_attribute(attr, val)
            except (RuntimeError, IndexError):
                pass
        tf = carla.Transform(  # type: ignore[attr-defined]
            carla.Location(x=0.0, y=0.0, z=1.4), carla.Rotation(pitch=0.0)
        )
        lidar = world.spawn_actor(bp, tf, attach_to=ego)
        q = self._make_queue()
        lidar.listen(q.put)
        self.queues["lidar"] = q
        self.sensors.append(lidar)
        return q

    def drain(self, name: str) -> Any:
        """Return the most recent sensor sample, draining older ones."""
        q = self.queues[name]
        data = None
        while not q.empty():
            data = q.get_nowait()
        return data

    def reset(self) -> None:
        for q in self.queues.values():
            while not q.empty():
                q.get_nowait()

    def destroy(self) -> None:
        # Catch *everything* (incl. the C++ "destroyed actor" runtime_error that
        # Boost.Python may raise) so cleanup can never abort the process via
        # std::terminate when a sensor handle has gone stale server-side.
        for s in self.sensors:
            try:
                if s.is_alive:
                    s.stop()
                    s.destroy()
            except Exception:
                pass
        self.sensors.clear()
        self.queues.clear()


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------
def destroy_actors(actors: list) -> None:
    """Best-effort destroy for a mixed list of actors / (walker, controller) tuples.

    Never raises: a stale/destroyed actor handle must not abort the process.
    """
    for a in actors:
        try:
            if isinstance(a, tuple):
                walker, controller = a
                try:
                    controller.stop()
                except Exception:
                    pass
                for sub in (controller, walker):
                    try:
                        if sub.is_alive:
                            sub.destroy()
                    except Exception:
                        pass
            else:
                try:
                    if a.is_alive:
                        a.destroy()
                except Exception:
                    pass
        except Exception:
            pass


def load_map(client: "carla.Client", name: str) -> "carla.World":
    """Load a CARLA town (e.g. 'Town01'). Returns the new world."""
    return client.load_world(name)
