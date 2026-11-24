"""hello_drive: smoke test for the CARLA client/server setup (Phase 0).

Drives an ego vehicle from a spawn point to a goal ~`--min-dist` metres away using
CARLA's bundled `BasicAgent` (global route planner + PID). Optionally spawns NPC traffic
controlled by the Traffic Manager. Prints a one-line JSON summary for the system report.

Why this exists: it is the smallest program that touches every mechanism the real stack
depends on (sync mode, actor spawning, sensors, Traffic Manager, cleanup). If this is
flaky, nothing built on top will be reliable. See docs/concepts/carla_basics.md.

Usage (CARLA server must already be running):
    python scripts/hello_drive.py --npcs 0
    python scripts/hello_drive.py --npcs 40 --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass

import carla

try:
    # `agents` ships with the CARLA tarball (PythonAPI/carla), not the pip wheel,
    # so PYTHONPATH must include $CARLA_ROOT/PythonAPI/carla.
    from agents.navigation.basic_agent import BasicAgent
except ImportError as e:  # pragma: no cover - environment problem, explain it clearly
    sys.exit(f"Cannot import CARLA agents ({e}). Add $CARLA_ROOT/PythonAPI/carla to PYTHONPATH.")

DT = 0.05  # 20 Hz. Fixed step => same inputs give the same simulation (reproducibility).


@dataclass
class Summary:
    town: str
    npcs_requested: int
    npcs_spawned: int
    seed: int
    blind: bool
    reached_goal: bool
    route_len_m: float
    sim_time_s: float
    wall_time_s: float
    collisions: int
    collisions_vehicle: int
    collisions_other: int
    realtime_factor: float  # sim seconds per wall second; >1 means faster than real time
    dist_to_goal_m: float
    collided_with: list[str]


@dataclass
class CollisionEvent:
    actor_id: int
    type_id: str
    first_frame: int
    last_frame: int

    @property
    def duration_s(self) -> float:
        return (self.last_frame - self.first_frame) * DT


def collision_events(raw: list[tuple[int, int, str]], gap_frames: int = 20) -> list[CollisionEvent]:
    """Merge per-frame collision callbacks into distinct events.

    A new event starts when we touch a *different* actor, or the *same* actor again after
    contact was broken for more than `gap_frames` (20 frames = 1 s at 20 Hz). The gap is
    measured from the LAST contact frame. Measuring from the first frame turned one
    60-second shove into ~60 "collisions" (bug found in Phase 0).
    """
    open_by_actor: dict[int, CollisionEvent] = {}
    events: list[CollisionEvent] = []
    for frame, actor_id, type_id in sorted(raw):
        ev = open_by_actor.get(actor_id)
        if ev is not None and frame - ev.last_frame <= gap_frames:
            ev.last_frame = frame
        else:
            ev = CollisionEvent(actor_id, type_id, frame, frame)
            open_by_actor[actor_id] = ev
            events.append(ev)
    return events


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--tm-port", type=int, default=8000)
    p.add_argument("--town", default=None, help="Load this map first (e.g. Town03). Default: keep current.")
    p.add_argument("--npcs", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-dist", type=float, default=300.0, help="Min straight-line distance to goal [m].")
    p.add_argument("--timeout", type=float, default=600.0, help="Max simulated seconds before giving up.")
    p.add_argument("--blind", action="store_true",
                   help="Ignore vehicles and traffic lights: pure route following (what B0 is).")
    p.add_argument("--target-speed", type=float, default=30.0, help="BasicAgent target speed [km/h].")
    return p.parse_args()


def pick_start_goal(spawns: list[carla.Transform], rng: random.Random, min_dist: float):
    """Pick a start/goal pair at least `min_dist` apart so the drive includes several junctions."""
    for _ in range(1000):
        a, b = rng.sample(spawns, 2)
        if a.location.distance(b.location) >= min_dist:
            return a, b
    raise RuntimeError(f"No spawn pair ≥ {min_dist} m apart on this map.")


def spawn_npcs(client, world, tm, n: int, rng: random.Random, exclude: carla.Transform) -> list[int]:
    """Spawn `n` autopilot vehicles in one batch (one round-trip instead of n)."""
    bps = [bp for bp in world.get_blueprint_library().filter("vehicle.*")
           if int(bp.get_attribute("number_of_wheels")) == 4]
    spawns = [s for s in world.get_map().get_spawn_points() if s.location.distance(exclude.location) > 10.0]
    rng.shuffle(spawns)
    SpawnActor, SetAutopilot, FutureActor = (carla.command.SpawnActor, carla.command.SetAutopilot,
                                             carla.command.FutureActor)
    batch = [SpawnActor(rng.choice(bps), t).then(SetAutopilot(FutureActor, True, tm.get_port()))
             for t in spawns[:n]]
    # do_tick=True: in sync mode the spawned actors only appear after a world tick.
    results = client.apply_batch_sync(batch, True)
    return [r.actor_id for r in results if not r.error]


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)  # map loads can take >20 s
    world = client.load_world(args.town) if args.town else client.get_world()

    original_settings = world.get_settings()
    tm = client.get_trafficmanager(args.tm_port)
    actors: list[carla.Actor] = []
    npc_ids: list[int] = []
    collisions: list[str] = []

    try:
        # --- Synchronous mode: the server waits for our tick() instead of free-running.
        # Without it, the sim advances while Python is busy and results become timing-dependent.
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = DT
        world.apply_settings(settings)
        tm.set_synchronous_mode(True)  # TM must agree, or NPCs stutter / deadlock
        tm.set_random_device_seed(args.seed)

        cmap = world.get_map()
        start, goal = pick_start_goal(cmap.get_spawn_points(), rng, args.min_dist)

        ego_bp = world.get_blueprint_library().find("vehicle.lincoln.mkz_2020")
        ego_bp.set_attribute("role_name", "hero")  # convention used by the leaderboard
        ego = world.spawn_actor(ego_bp, start)
        actors.append(ego)

        col_bp = world.get_blueprint_library().find("sensor.other.collision")
        col = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego)
        actors.append(col)
        # The sensor fires on *every* physics frame with contact, so raw callbacks over-count;
        # collision_events() below turns them into distinct events.
        col.listen(lambda ev: collisions.append((ev.frame, ev.other_actor.id, ev.other_actor.type_id)))

        if args.npcs:
            npc_ids = spawn_npcs(client, world, tm, args.npcs, rng, exclude=start)
        world.tick()

        # BasicAgent brakes for lead vehicles and red lights by default (a crude safety layer).
        # --blind turns that off so we measure route following alone.
        agent = BasicAgent(ego, target_speed=args.target_speed,
                           opt_dict={"ignore_vehicles": args.blind, "ignore_traffic_lights": args.blind})
        agent.set_destination(goal.location)
        route_len = sum(a[0].transform.location.distance(b[0].transform.location)
                        for a, b in zip(agent._local_planner._waypoints_queue,
                                        list(agent._local_planner._waypoints_queue)[1:]))

        t0_wall, sim_t, reached = time.perf_counter(), 0.0, False
        first_frame = world.get_snapshot().frame
        while sim_t < args.timeout:
            if agent.done():
                reached = True
                break
            ego.apply_control(agent.run_step())
            world.tick()
            sim_t += DT
        wall = time.perf_counter() - t0_wall

        events = collision_events(collisions)
        n_veh = sum(1 for e in events if e.type_id.startswith("vehicle."))

        s = Summary(town=cmap.name.split("/")[-1], npcs_requested=args.npcs, npcs_spawned=len(npc_ids),
                    seed=args.seed, blind=args.blind, reached_goal=reached, route_len_m=round(route_len, 1),
                    sim_time_s=round(sim_t, 2), wall_time_s=round(wall, 2),
                    collisions=len(events), collisions_vehicle=n_veh, collisions_other=len(events) - n_veh,
                    realtime_factor=round(sim_t / wall, 2) if wall > 0 else math.nan,
                    dist_to_goal_m=round(ego.get_location().distance(goal.location), 1),
                    collided_with=[f"t={(e.first_frame - first_frame) * DT:.1f}s:{e.type_id}"
                                   f"(contact {e.duration_s:.1f}s)" for e in events])
        print(json.dumps(asdict(s)))
        return 0 if reached else 1

    finally:
        # Always restore async mode: a server left in sync mode with no client ticking it
        # looks "frozen" to the next script.
        for a in actors:
            if a.type_id.startswith("sensor."):
                a.stop()
        client.apply_batch([carla.command.DestroyActor(i) for i in npc_ids])
        for a in reversed(actors):
            a.destroy()
        tm.set_synchronous_mode(False)
        world.apply_settings(original_settings)


if __name__ == "__main__":
    sys.exit(main())
