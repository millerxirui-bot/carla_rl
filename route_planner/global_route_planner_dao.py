# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
This module provides implementation for GlobalRoutePlannerDAO
"""

import numpy as np


class GlobalRoutePlannerDAO(object):
    """
    This class is the data access layer for fetching data
    from the carla server instance for GlobalRoutePlanner
    """

    def __init__(self, wmap, sampling_resolution=1):
        """get_topology
        Constructor

        wmap    :   carl world map object
        """
        self._sampling_resolution = sampling_resolution
        self._wmap = wmap

    def get_topology(self):
        """
        Accessor for topology.
        This function retrieves topology from the server as a list of
        road segments as pairs of waypoint objects, and processes the
        topology into a list of dictionary objects.

        return: list of dictionary objects with the following attributes
                entry   -   waypoint of entry point of road segment
                entryxyz-   (x,y,z) of entry point of road segment
                exit    -   waypoint of exit point of road segment
                exitxyz -   (x,y,z) of exit point of road segment
                path    -   list of waypoints separated by 1m from entry
                            to exit
        """
        topology = []
        # Retrieving waypoints to construct a detailed topology
        for segment in self._wmap.get_topology():
            wp1, wp2 = segment[0], segment[1]
            l1, l2 = wp1.transform.location, wp2.transform.location
            # Rounding off to avoid floating point imprecision
            x1, y1, z1, x2, y2, z2 = np.round([l1.x, l1.y, l1.z, l2.x, l2.y, l2.z], 0)
            wp1.transform.location, wp2.transform.location = l1, l2
            seg_dict = dict()
            seg_dict['entry'], seg_dict['exit'] = wp1, wp2
            seg_dict['entryxyz'], seg_dict['exitxyz'] = (x1, y1, z1), (x2, y2, z2)
            seg_dict['path'] = []
            endloc = wp2.transform.location
            if wp1.transform.location.distance(endloc) > self._sampling_resolution:
                # 2026-10-18: guard .next() for emptiness. Waypoint.next(d)
                # returns [] when the wp is within d of its LANE END (lane
                # drop / merge / tile-seam stub / dead-end). On small maps
                # (Town01-05) every entry wp has a successor within
                # sampling_resolution so the unguarded [0] always worked; on
                # a tiled Large Map (Town12) many segments' entry wp sits at a
                # lane end -> .next(d) returns [] -> [0] raised IndexError
                # ("list index out of range") and aborted the whole planner
                # build. Now: if no successor, the path for this segment just
                # ends there (stays empty); the segment still links
                # entry->exit in the graph.
                _nxt = wp1.next(self._sampling_resolution)
                if _nxt:
                    w = _nxt[0]
                    while w.transform.location.distance(endloc) > self._sampling_resolution:
                        seg_dict['path'].append(w)
                        _nxt = w.next(self._sampling_resolution)
                        if not _nxt:
                            break  # lane ended before reaching endloc (merge/drop/tile seam)
                        w = _nxt[0]
            else:
                _nxt = wp1.next(self._sampling_resolution / 2.0)
                if _nxt:
                    seg_dict['path'].append(_nxt[0])
                # else: short segment at a lane end -> path stays empty
            topology.append(seg_dict)
        return topology

    def get_waypoint(self, location):
        """
        The method returns waypoint at given location
        """
        waypoint = self._wmap.get_waypoint(location)
        return waypoint

    def get_resolution(self):
        """ Accessor for self._sampling_resolution """
        return self._sampling_resolution