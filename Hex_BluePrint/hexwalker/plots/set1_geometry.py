"""
walker_frames.py

Still frames of the walker exactly as the GUI draws it (hex_simulation.py)
for schematics 

"""

from pathlib import Path

import numpy as np
from matplotlib.transforms import Affine2D
from scipy.spatial import ConvexHull

import matplotlib
matplotlib.use("Agg")   # draw off screen, no window

from hexwalker.simulation.hex_simulation import HexSimulation, TICKS_PER_FRAME

FIGURES = Path(__file__).parents[2] / "figures" / "walker_frames"
MODE = "cruse"
TARGET_NOISE = 0.01   # BL
N_TICKS = 600         # 1.2 s of fly time, enough scatter for the ellipses
ZOOM = 2.5            # the GUI's default zoom
SEED = 0              # same noise every run, so the frames are reproducible
POSE_PROGRESS = 0.3   # pose: L2, R1, R3 30 % into stance, L1, R2, L3 30 % into swing
SWING_TRIPOD = (0, 4, 2)   # L1, R2, L3 (leg indices L1 L2 L3 R1 R2 R3 = 0 to 5)

FRAMES = {            # frame number: the layers it shows
    1: ("body",),
    2: ("body", "legs"),
    3: ("body", "legs", "polygon"),
    4: ("body", "legs", "areas"),
    5: ("body", "legs", "areas", "noise"),
}


def run_simulation() -> HexSimulation:
    # the GUI, run without a window: Default strengths, then N_TICKS ticks
    np.random.seed(SEED)
    sim = HexSimulation(mode=MODE)
    sim._apply_default_strengths(None)
    sim.noise_slider.set_val(TARGET_NOISE)
    sim.zoom_slider.set_val(ZOOM)
    sim.show_ellipses = True
    sim.paused = False
    for frame in range(N_TICKS // TICKS_PER_FRAME):
        sim.animate(frame)
    return sim


def set_textbook_pose(sim: HexSimulation) -> None:
    # a clean tripod moment instead of wherever the run stopped:
    # noiseless targets, one tripod early in stance, the other early in swing
    # (the same pose as set 1). Foot areas and noise clouds keep the run's data.
    for i, leg in enumerate(sim.walker.legs):
        leg.noisy_anterior_extreme_position = leg.anterior_extreme_position.copy()
        leg.noisy_posterior_extreme_position = leg.posterior_extreme_position.copy()
        td = leg.touchdown_phase
        if i in SWING_TRIPOD:
            leg.place_at_phase(POSE_PROGRESS * td)
        else:
            leg.place_at_phase(td + POSE_PROGRESS * (2 * np.pi - td))
    # redraw feet, legs and polygon the way animate() does
    for i, geom in enumerate(sim.walker.get_world_geometry()):
        colour = '#e8000b' if geom.ground_contact else '#00e64d'
        sim.tarsus_markers[i].set_markerfacecolor(colour)
        sim.tarsus_markers[i].set_data([geom.tarsus[0]], [geom.tarsus[1]])
        sim.leg_segments[i].set_data([geom.origin[0], geom.tarsus[0]],
                                     [geom.origin[1], geom.tarsus[1]])
    grounded = sim.walker.get_support_polygon_grounded_positions()[:, :2]
    sim.stability_polygon.set_xy(grounded[ConvexHull(grounded).vertices])


def feet_down(sim: HexSimulation) -> int:
    # how many feet are in stance right now
    return sum(leg.ground_contact for leg in sim.walker.legs)


def layers(sim: HexSimulation) -> dict:
    # the GUI's own drawn objects, grouped by layer
    return {
        "body": [sim.body_line, sim.com_marker, sim.body_x_axis, sim.body_y_axis],
        "legs": sim.leg_segments + sim.tarsus_markers
                + sim.platonic_aep_markers + sim.platonic_pep_markers,
        "polygon": [sim.stability_polygon],
        "areas": sim.workspace_blobs,
        "noise": sim.aep_scatter + sim.pep_scatter
                 + sim.noisy_aep_markers + sim.noisy_pep_markers
                 + sim.aep_ellipses + sim.pep_ellipses,
    }


def to_body_frame(sim: HexSimulation, artists: list) -> None:
    # turn the whole picture by minus the heading, around the body's position,
    # so the body points straight up; distances and angles between parts stay the same
    x, y = sim.walker.body_position[:2]
    turn = Affine2D().rotate_around(x, y, -sim.walker.body_orientation)
    for artist in artists:
        artist.set_transform(turn + sim.ax.transData)


def save_walker_panel(sim: HexSimulation, path_stem: Path) -> None:
    # save only the walker panel, nothing around it
    ax = sim.ax
    ax.grid(False)
    ax.axis("off")
    sim.fig.canvas.draw()
    panel = ax.get_window_extent().transformed(sim.fig.dpi_scale_trans.inverted())
    for ext in ("svg", "png"):
        sim.fig.savefig(f"{path_stem}.{ext}", bbox_inches=panel, dpi=300)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    sim = run_simulation()
    set_textbook_pose(sim)
    groups = layers(sim)
    sim.trajectory_line.set_visible(False)   # not part of this story
    to_body_frame(sim, [a for artists in groups.values() for a in artists])
    for number, shown in FRAMES.items():
        for name, artists in groups.items():
            for artist in artists:
                artist.set_visible(name in shown)
        save_walker_panel(sim, FIGURES / f"walker_frame{number}")
    print(f"pose: {feet_down(sim)} feet down, stability margin {sim.walker.get_stability_margin():.3f} BL")
    print(f"heading drift removed: {np.degrees(sim.walker.body_orientation):.1f} degrees")
    print(f"saved {len(FRAMES)} frames in {FIGURES}")