"""SCRATCH DIAGNOSTIC ONLY (never used for real runs): log ParkingCrossingPedestrian trigger + walker motion.

Loaded automatically by Python via EXTRA_PYTHONPATH; wraps scenario_runner atomics in memory (files untouched).
Writes JSON lines to $DIAG_LOG.
"""
import json
import os

_LOG = os.environ.get("DIAG_LOG")

if _LOG:
    try:
        import py_trees
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
        from srunner.scenariomanager.scenarioatomics import atomic_behaviors as ab
        from srunner.scenariomanager.scenarioatomics import atomic_trigger_conditions as tc
        from srunner.scenariomanager.timer import GameTime

        def log(**kw):
            with open(_LOG, "a") as f:
                f.write(json.dumps({"t": round(GameTime.get_time(), 2), **kw}) + "\n")

        def wrap_update(cls, name):
            orig = cls.update

            def update(self):
                st = orig(self)
                n = getattr(self, "_diag_n", 0)
                self._diag_n = n + 1
                if st != py_trees.common.Status.RUNNING or n % 10 == 0:
                    loc = getattr(self, "_target_location", None) or getattr(self, "_location", None)
                    ego = CarlaDataProvider.get_location(self._actor)
                    v = CarlaDataProvider.get_velocity(self._actor)
                    log(atomic=name, status=str(st), tick=n, ego=[round(ego.x, 1), round(ego.y, 1)] if ego else None,
                        target=[round(loc.x, 1), round(loc.y, 1)] if loc is not None else None,
                        dist=round(ego.distance(loc), 2) if (ego and loc is not None) else None, v=round(v, 2))
                return st
            cls.update = update

        wrap_update(tc.InTimeToArrivalToLocation, "TTA")
        wrap_update(tc.InTriggerDistanceToLocation, "TriggerDist")

        kv_init, kv_upd = ab.KeepVelocity.initialise, ab.KeepVelocity.update

        def initialise(self):
            kv_init(self)
            log(atomic="KeepVelocity.init", actor=self._actor.id, type=getattr(self, "_type", None),
                control=str(getattr(self, "_control", None)))

        def update(self):
            st = kv_upd(self)
            n = getattr(self, "_diag_n", 0)
            self._diag_n = n + 1
            if st != py_trees.common.Status.RUNNING or n % 5 == 0:
                v = self._actor.get_velocity()
                tr = self._actor.get_transform()
                log(atomic="KeepVelocity", status=str(st), actor=self._actor.id, speed=round((v.x**2 + v.y**2) ** 0.5, 2),
                    loc=[round(tr.location.x, 2), round(tr.location.y, 2)], moved=round(self._distance, 2))
            return st

        ab.KeepVelocity.initialise, ab.KeepVelocity.update = initialise, update
    except Exception as e:  # never break the run
        with open(_LOG, "a") as f:
            f.write(json.dumps({"diag_error": repr(e)}) + "\n")
