"""SCRATCH: B0 + a fixed wall-clock delay per tick (no BEV, no extra API calls). Tests whether outcomes depend on
agent compute time on large maps. Delay in ms from env SLEEP_MS."""
import os
import time

from agent.b2d_agent import ModularAgent

DELAY = float(os.environ.get("SLEEP_MS", "15")) / 1000.0


def get_entry_point():
    return "SleepAgent"


class SleepAgent(ModularAgent):
    def run_step(self, input_data, timestamp):
        time.sleep(DELAY)
        return super().run_step(input_data, timestamp)
