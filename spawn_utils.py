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


def spawn_vehicles(
    world: "carla.World", tm: "carla.Client", num: int, port: int = 8000, rng: random.Random | None = None
) -> list:
    """Spawn `num` NPC vehicles under TrafficManager control (sync mode aware)."""
    rng = rng or random
    bps = world.get_blueprint_library()
    car_bps = [b for b in bps.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]

    spawn_points = world.get_map().get_spawn_points()
    # keep index 0 for ego
    free = list(range(1, len(spawn_points)))
    rng.shuffle(free)

    actors: list = []
    for _ in range(num):
        if not free:
            break
        loc = spawn_points[free.pop()]
        bp = rng.choice(car_bps)
        try:
            veh = world.try_spawn_actor(bp, loc)
        except RuntimeError:
            veh = None
        if veh is None:
            continue
        # 0.9.16: set_autopilot is a Vehicle method; the TM port is the 2nd arg
        # (assigns the vehicle to our synchronous TrafficManager on `port`).
        veh.set_autopilot(True, port)
        actors.append(veh)
    return actors


# ---------------------------------------------------------------------------
# Walkers (best-effort; guarded so the env still works if nav is unavailable)
# ---------------------------------------------------------------------------
def spawn_walkers(world: "carla.World", num: int, rng: random.Random | None = None) -> list:
    """Spawn pedestrians with AI controllers and random navigation targets."""
    rng = rng or random
    if num <= 0:
        return []

    bps = world.get_blueprint_library()
    walker_bps = bps.filter("walker.pedestrian.*")
    controller_bp = bps.find("controller.ai.walker")

    spawn_points = world.get_map().get_spawn_points()
    free = list(range(1, len(spawn_points)))
    rng.shuffle(free)

    created: list = []
    for _ in range(num):
        if not free:
            break
        loc = spawn_points[free.pop()]
        try:
            walker_bp = rng.choice(walker_bps)
            walker = world.spawn_actor(walker_bp, loc)
            # AI walker controller attaches to the walker (default rigid attachment).
            controller = world.spawn_actor(
                controller_bp, carla.Transform(), attach_to=walker
            )
            controller.start()
            target = world.get_random_location_from_navigation()  # 0.9.16 name
            if target is not None:
                controller.go_to_location(target)
            controller.target_speed = 1.0 + rng.random()
            created.append((walker, controller))
        except RuntimeError:
            continue
    return created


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
        self, world: "carla.World", ego: "carla.Actor", width: int, height: int, fov: float = 90.0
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
        self.queues["camera"] = q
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
