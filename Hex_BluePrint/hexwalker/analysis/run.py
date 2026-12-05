from pathlib import Path
import numpy as np
from hexwalker.body.insect_body import InsectBody
from hexwalker.core.hex_walker import HexWalker
from hexwalker.analysis.recorder import Recorder

PROJECT = Path(__file__).resolve().parents[2]
BODY_FILE = PROJECT / "hexwalker" / "body" / "flySilhouette.mat"
RUNS_DIR = PROJECT / "runs"


def run_and_record(name, mode="phase", start="tripod", seed=0, n_ticks=None,
                   n_cycles=50, dt=0.02, strengths="default", speed=None, target_noise=0.005, clock_noise=0.0):
    np.random.seed(seed)
    body = InsectBody(str(BODY_FILE))
    walker = HexWalker(1, body, np.array([0.0, 0.0, 0.0]), 0.0, dt,
                       random_start_phases=(start == "random"), mode=mode)
    if isinstance(start, (list, tuple)):
        for leg, p in zip(walker.legs, start):
            leg.place_at_phase(p)
    if strengths == "default":
        strengths = walker.default_strengths
    for name_, value in strengths.items():
        walker.set_strength(name_, value)
    if speed is not None:
        walker.set_speed(speed)
    walker.set_target_noise(target_noise)
    walker.set_clock_noise(clock_noise)
    if n_ticks is None:
        n_ticks = round(n_cycles * walker.legs[0].cycle_ticks)

    recorder = Recorder(walker, seed=seed)
    recorder.record()
    for _ in range(n_ticks):
        walker.update()
        recorder.record()

    RUNS_DIR.mkdir(exist_ok=True)
    path = RUNS_DIR / f"{name}.npz"
    recorder.save(path)
    recorder.save_csv(path)
    return path

def free_path(name: str) -> Path:
    path = RUNS_DIR / f"{name}.npz"
    n = 2
    while path.exists():
        path = RUNS_DIR / f"{name}_{n}.npz"
        n += 1
    return path