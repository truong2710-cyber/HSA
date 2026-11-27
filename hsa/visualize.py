"""Plotting helpers: 2D deployment figures and 3D terrain renderings."""
import os
from typing import Sequence

import matplotlib.patches as pat
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from hsa.objective import ObjectiveFunction
from hsa.utils import make_targets


def draw(harmony, types, target_covered, savepath, H, W, R, cell_H, cell_W):
    """Save a 2D figure of covered/uncovered targets, sensors and sensing ranges."""
    targets = make_targets(W, H, cell_W, cell_H)
    used = [p for p in harmony if p[0] != -1 and p[1] != -1]
    xused = [p[0] for p in used]
    yused = [p[1] for p in used]

    fig, ax = plt.subplots(1)
    ax.set_xlim(-10, W + 10)
    ax.set_ylim(-10, H + 10)
    labelled = set()
    for target in targets:
        covered = target in target_covered
        color, label = ("ro", "covered target") if covered else ("bo", "uncovered target")
        ax.plot([target[0]], [target[1]], color, markersize=12, zorder=1,
                label=None if label in labelled else label)
        labelled.add(label)

    ax.scatter(xused, yused, marker="^", color="tab:orange", s=150, label="sensor", zorder=2)
    for s, (x, y) in enumerate(zip(xused, yused)):
        ax.add_patch(plt.Circle((x, y), R[types[s]], color="b", fill=False, label="sensing range" if s == 0 else None))
    ax.add_patch(pat.Rectangle((0, 0), W, H, linewidth=3, edgecolor="black", facecolor="none"))
    ax.set_aspect("equal", adjustable="datalim")
    ax.xaxis.set_major_locator(MultipleLocator(cell_H))
    ax.yaxis.set_major_locator(MultipleLocator(cell_H))
    ax.grid(which="major", linestyle="--")
    ax.legend()
    fig.savefig(savepath)
    plt.close(fig)


def plot_3d(data_asc, sensors, types, radius, savepath="./3d_hsa.pdf", w=1000, h=1000, cellw=100, cellh=100):
    """Render sensors, targets and terrain in 3D and save the figure to ``savepath``."""
    targets = make_targets(w, h, cellw, cellh)

    xused = []
    yused = []
    for x in sensors:
        if x[0] == -1 or x[1] == -1:
            continue
        xused.append(x[0])
        yused.append(x[1])
    sensors = list(zip(xused, yused))
    sensors = [list(x) for x in sensors]

    obj_func = ObjectiveFunction(hmv=100, hms=50, targets=targets, types=2, radius=radius, w=w, h=h,
                                 cell_h=cellh, cell_w=cellw)
    _, covered_targets = obj_func.coverage_ratio(sensors, types)   
    uncovered_targets = []
    for t in targets:
        if t not in covered_targets:
            uncovered_targets.append(t)

    # uncovered_targets = targets

    def scatter(Points, c, marker, name, s, order=1):
        x, y, z = zip(*[Point for Point in Points])
        ax.scatter(x, y, z, c=c, marker=marker, label=name, s=s, alpha=1, zorder=order)

    def plot_sphere(center, radius, ax):
        # Create a meshgrid of points within the sphere
        theta = np.linspace(0, 2 * np.pi, 100)
        phi = np.linspace(0, np.pi, 100)
        theta, phi = np.meshgrid(theta, phi)

        x = center[0] + radius * np.sin(phi) * np.cos(theta)
        y = center[1] + radius * np.sin(phi) * np.sin(theta)
        z = center[2] + radius * np.cos(phi)

        # plot the sphere
        ax.plot_surface(x, y, z, color='b', alpha=0.1)

    ax = plt.figure(figsize=(20, 20)).add_subplot(projection='3d')
    for i in range(len(targets)):
        targets[i].append(data_asc[int(targets[i][0]//25)][int(targets[i][1]//25)])
    for i in range(len(sensors)):
        sensors[i].append(data_asc[int(sensors[i][0]//25)][int(sensors[i][1]//25)])
        plot_sphere(sensors[i], radius=radius[types[i]], ax=ax)

    scatter(uncovered_targets, c='r', marker='o', name='uncovered target', s=100, order=2)
    scatter(covered_targets, c='b', marker='o', name='covered target', s=100, order=2)
    scatter(sensors, c='tab:orange', marker='^', name='sensor', s=100, order=1)

    _x = [25 * i for i in range(len(data_asc))]
    _y = [25 * i for i in range(len(data_asc))]
    _xx, _yy = np.meshgrid(_x, _y)
    x, y = _xx.ravel(), _yy.ravel()

    top = []

    bottom = np.zeros_like(top)
    width = depth = 25

    minx = []
    maxx = []

    for i in range(len(data_asc)):
        minx.append(min(data_asc[i]))
        maxx.append(max(data_asc[i]))

    for i in range(len(data_asc)):
        for j in range(len(data_asc[i])):
            top.append(data_asc[j][i])

    bottom = [0 for i in range(len(top))]
    ax.bar3d(x, y, bottom, width, depth, top, shade=True, alpha=0.001)
    ax.set_zlim(0, 1000)
    ax.set_xlabel('X', fontsize=20, labelpad=14)
    ax.set_ylabel('Y', fontsize=20, labelpad=24)
    ax.set_zlabel('Z', fontsize=20, labelpad=18)
    ax.tick_params(axis='x', labelsize=20)
    ax.tick_params(axis='y', labelsize=20, pad=10)
    ax.tick_params(axis='z', labelsize=20, pad=12)

    major_ticks = np.arange(0, 1001, 100)
    ax.set_xticks(major_ticks)
    ax.set_yticks(major_ticks)
    # And a corresponding grid
    ax.grid(which='both')
    # Or if you want different settings for the grids:
    # ax.grid(which='major', alpha=0.5)
    # vertices = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0], [0, 0, 0]])
    # # Plot the square
    # ax.plot(vertices[:,0], vertices[:,1], vertices[:,2], color='b')
    plt.legend(fontsize=20)
    ax.axis('equal')
    if os.path.isfile(savepath):
        os.remove(savepath)
    plt.savefig(savepath)
    plt.close("all")
