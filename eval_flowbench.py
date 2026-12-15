import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from FNO import  FNO_network
from load_flowbench import test, test_X, test_Y, Y_scale

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

model = FNO_network(3, 3, modes=16, width=64, n_blocks=4).to(device)
model.load_state_dict(torch.load("fno_flowbench.pth", map_location=device))
model.eval()

with torch.no_grad():
    pred = torch.cat([model(xb.to(device)).cpu() for xb in test_X.split(16)]).numpy() * Y_scale
true = test_Y.numpy() * Y_scale

mask = test_X[:, 0].numpy() == 1
fluid = ~mask
Re = 10 ** test_X[:, 1, 0, 0].numpy()
family = np.where(test)[0] // 1000

names = ["u", "v", "p"]
N = len(true)
L = 2.0
dx = L / 255
x = np.linspace(0, L, 256)


# errors in the fluid region only
err = (pred - true) * fluid[:, None]
rel_l2 = np.linalg.norm(err, axis=(2, 3)) / np.linalg.norm(true * fluid[:, None], axis=(2, 3))
rmse = np.sqrt((err**2).sum((0, 2, 3)) / fluid.sum())

print(f"test samples: {N}\n")
print("field   mean rel L2   median     95th %     RMSE")
for i, name in enumerate(names):
    print(f"{name:5s}   {rel_l2[:, i].mean():.4f}        {np.median(rel_l2[:, i]):.4f}     "
          f"{np.percentile(rel_l2[:, i], 95):.4f}     {rmse[i]:.2e}")

print("\nmean rel L2 (u, v, p)")
for k, name in enumerate(["harmonics", "nurbs", "skelneton"]):
    print(f"{name:12s}", np.round(rel_l2[family == k].mean(0), 4))
for lo, hi in [(10, 100), (100, 400), (400, 1001)]:
    sel = (Re >= lo) & (Re < hi)
    print(f"Re {lo}-{hi}".ljust(12), np.round(rel_l2[sel].mean(0), 4))


# physics: derivatives only where the whole stencil is in the fluid
inner = fluid.copy()
for axis in [1, 2]:
    inner &= np.roll(fluid, 1, axis) & np.roll(fluid, -1, axis)
inner = inner[:, 2:-2, 2:-2]

def div_and_vort(f):
    u, v = f[:, 0], f[:, 1]
    div = np.gradient(u, dx, axis=2) + np.gradient(v, dx, axis=1)
    vort = np.gradient(v, dx, axis=2) - np.gradient(u, dx, axis=1)
    return div[:, 2:-2, 2:-2] * inner, vort[:, 2:-2, 2:-2] * inner

div_p, vort_p = div_and_vort(pred)
div_t, vort_t = div_and_vort(true)

print(f"\nRMS divergence      prediction {np.sqrt((div_p**2).sum() / inner.sum()):.3e}"
      f"   simulation {np.sqrt((div_t**2).sum() / inner.sum()):.3e}")
print(f"vorticity rel L2    {np.linalg.norm(vort_p - vort_t) / np.linalg.norm(vort_t):.4f}")
speed = np.hypot(pred[:, 0], pred[:, 1])
print(f"mean speed inside the obstacle (should be 0): {speed[mask].mean():.2e}")


# ---------------- plots ----------------
os.makedirs("results", exist_ok=True)

def show_field(ax, f, solid, cmap, vmin, vmax):
    cmap = plt.get_cmap(cmap).copy()
    cmap.set_bad("0.6")          # obstacle in grey
    im = ax.imshow(np.where(solid, np.nan, f), origin="lower", extent=[0, L, 0, L],
                   cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, shrink=0.8)


# fields for the median and the worst sample
order = np.argsort(rel_l2.mean(1))
for label, i in [("median", order[N // 2]), ("worst", order[-1])]:
    fig, axes = plt.subplots(3, 3, figsize=(11, 9.5), layout="constrained")
    for c, name in enumerate(names):
        vmax = np.percentile(np.abs(true[i, c][fluid[i]]), 99)
        e = np.abs(pred[i, c] - true[i, c])
        show_field(axes[c, 0], true[i, c], mask[i], "RdBu_r", -vmax, vmax)
        show_field(axes[c, 1], pred[i, c], mask[i], "RdBu_r", -vmax, vmax)
        show_field(axes[c, 2], e, mask[i], "Blues", 0, np.percentile(e[fluid[i]], 99))
        axes[c, 0].set_title(f"{name}  simulation")
        axes[c, 1].set_title(f"{name}  FNO")
        axes[c, 2].set_title(f"|error|  (rel L2 = {rel_l2[i, c]:.3f})")
    fig.suptitle(f"{label} test sample, Re = {Re[i]:.0f}")
    plt.savefig(f"results/flowbench_fields_{label}.png", dpi=150)


# streamlines at low, medium and high Re
picks = [np.argmin(np.abs(Re - r)) for r in [10, 300, 1000]]
fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
for col, i in enumerate(picks):
    for row, (f, label) in enumerate([(true, "simulation"), (pred, "FNO")]):
        u = np.where(mask[i], np.nan, f[i, 0])
        v = np.where(mask[i], np.nan, f[i, 1])
        ax = axes[row, col]
        show_field(ax, np.hypot(u, v), mask[i], "viridis", 0, 0.6)
        ax.streamplot(x, x, u, v, color="white", density=1.3, linewidth=0.7, arrowsize=0.7)
        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
        ax.set_title(f"{label}, Re = {Re[i]:.0f}")
fig.suptitle("speed and streamlines")
plt.savefig("results/flowbench_streamlines.png", dpi=150)


# error against Reynolds number
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, layout="constrained")
for c, ax in enumerate(axes):
    ax.scatter(Re, rel_l2[:, c], s=12, alpha=0.5, color="#2a78d6", edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Re")
    ax.set_title(names[c])
    ax.grid(alpha=0.3)
axes[0].set_ylabel("relative L2 error")
plt.savefig("results/flowbench_error_vs_Re.png", dpi=150)


# velocity profiles along x = 0.25 and y = 0.25
j = 32          # x = y = 0.25 on the 256 grid
fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
for col, i in enumerate(picks):
    for row, (t, p, xlabel, ylabel) in enumerate([
            (true[i, 0, :, j], pred[i, 0, :, j], "y", "u at x = 0.25"),
            (true[i, 1, j, :], pred[i, 1, j, :], "x", "v at y = 0.25")]):
        ax = axes[row, col]
        ax.plot(x, t, color="black", lw=2, label="simulation")
        ax.plot(x, p, color="#2a78d6", lw=2, ls="--", label="FNO")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Re = {Re[i]:.0f}")
        ax.grid(alpha=0.3)
axes[0, 0].legend(frameon=False)
plt.savefig("results/flowbench_profiles.png", dpi=150)

plt.show()
