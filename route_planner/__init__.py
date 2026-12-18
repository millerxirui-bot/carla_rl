# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.
"""Self-contained vendored CARLA GlobalRoutePlanner.

Carla-sim/carla's PythonAPI agents are no longer reachable at their canonical
GitHub path (the repo returns 404 as of 2026-10), so this package vendors the
two pure-Python files needed for high-level route planning and makes them
self-contained (the upstream RoadOption enum and tools.misc.vector helper are
inlined) so it has no dependency on the rest of the carla.agents package tree.

API (matches the CARLA 0.9.x DAO-based GlobalRoutePlanner):

    dao = GlobalRoutePlannerDAO(world_map, sampling_resolution=2.0)
    grp = GlobalRoutePlanner(dao)
    grp.setup()
    trace = grp.trace_route(start_location, end_location)
    # -> list of (carla.Waypoint, RoadOption) from start to end

Only depends on: numpy, networkx, and the carla C++ bindings (carla.Waypoint,
carla.Map, carla.LaneChange, carla.LaneType).
"""

from .global_route_planner import GlobalRoutePlanner, RoadOption, vector
from .global_route_planner_dao import GlobalRoutePlannerDAO

__all__ = [
    "GlobalRoutePlanner",
    "GlobalRoutePlannerDAO",
    "RoadOption",
    "vector",
]
