"""Modular autonomous-driving stack (Phase 2 architecture pivot).

Replaces the end-to-end "PPO-as-decider" path with a modular, verifiable stack:
  perception -> prediction -> planner -> controller -> safety_monitor

All modules speak ONLY the typed contract in `messages.py` at their boundaries
(pure-Python dataclasses, NO carla/torch deps) so each is unit-testable in
isolation. The PPO may survive as a perception/behavior component, NOT as the
driving decider -- this is the structural prerequisite for a certifiable
safety case (the end-to-end RL black box has none).

CANDIDATE architecture shape -- not certified, not deployed, not "L4".
First honest "L4" is Phase 8 only (real HW + ISO 26262 cert + fleet validation).
Integration with live CARLA needs exclusive sync-mode access (user kills the
PPO supervisor via `!`); unit tests here run offline with stub modules.
"""
