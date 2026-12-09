from pathlib import Path

import lightkurve as lk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from matplotlib.colors import Normalize
from scipy.optimize import least_squares

HERE = Path(__file__).parent
P_ECLIPSE = 2.527804
T0_BTJD = 2459826.50864 - 2457000.0
DUR = 0.126
ALL_SECTORS = (56, 57, 58, 59, 60, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84)
PLOT_SECTORS = (56, 84)
SOURCES = SkyCoord([292.978444990, 292.980957691] * u.deg, [69.271978544, 69.272600332] * u.deg)


def gaussian_centroid(image, xr, yr, radius=3):
    yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
    use = (np.abs(xx - xr) <= radius) & (np.abs(yy - yr) <= radius)
    x, y, z = xx[use], yy[use], image[use]
    def residuals(p):
        amp, x0, y0, sx, sy, off, gx, gy = p
        return amp * np.exp(-0.5 * ((x - x0) / sx) ** 2 - 0.5 * ((y - y0) / sy) ** 2) + off + gx * (x - xr) + gy * (y - yr) - z
    med = np.nanmedian(z)
    fit = least_squares(residuals, [np.nanmax(z) - med, xr, yr, 0.8, 0.8, med, 0.0, 0.0],
                        bounds=([0.0, xr - 1.5, yr - 1.5, 0.3, 0.3, -np.inf, -np.inf, -np.inf],
                                [np.inf, xr + 1.5, yr + 1.5, 2.5, 2.5, np.inf, np.inf, np.inf]))
    return fit.x[1], fit.x[2]


def event_difference_images(time, flux, finite):
    cycle = np.rint((time - T0_BTJD) / P_ECLIPSE).astype(int)
    dt = time - (T0_BTJD + cycle * P_ECLIPSE)
    images = []
    for event in np.unique(cycle):
        this = (cycle == event) & finite
        inside = this & (np.abs(dt) < 0.35 * DUR)
        before = this & (dt < -0.8 * DUR) & (dt > -2.5 * DUR)
        after = this & (dt > 0.8 * DUR) & (dt < 2.5 * DUR)
        out = before | after
        if inside.sum() < 5 or before.sum() < 3 or after.sum() < 3:
            continue
        design = np.column_stack([np.ones(out.sum()), dt[out]])
        baseline = np.linalg.lstsq(design, flux[out].reshape(out.sum(), -1), rcond=None)[0][0].reshape(flux.shape[1:])
        images.append(baseline - np.mean(flux[inside], axis=0))
    return np.asarray(images)


def bootstrap_centroid_errors(images, xr, yr, seed):
    rng = np.random.default_rng(seed)
    c = np.asarray([gaussian_centroid(np.median(images[rng.integers(0, len(images), len(images))], axis=0), xr, yr)
                    for _ in range(1000)])
    return np.percentile(c[:, 0], (16, 84)), np.percentile(c[:, 1], (16, 84))


panels, offsets = [], []
for sector in ALL_SECTORS:
    path = next((HERE / "data" / "mastDownload" / "HLSP").glob(f"*s{sector:04d}*/*tp.fits"))
    tpf = lk.TessTargetPixelFile(str(path), quality_bitmask="default")
    flux = tpf.flux.value
    images = event_difference_images(tpf.time.value, flux, np.isfinite(flux).all(axis=(1, 2)))
    diff = np.median(images, axis=0)
    (xg, xn), (yg, yn) = tpf.wcs.world_to_pixel(SOURCES)
    xe, ye = gaussian_centroid(diff, xg, yg)
    offsets.append(np.hypot(xe - xg, ye - yg))
    print(f"Sector {sector}: events {len(images)}, eclipse-giant {offsets[-1]:.3f} pix, "
          f"eclipse-neighbour {np.hypot(xe - xn, ye - yn):.3f} pix")
    if sector in PLOT_SECTORS:
        panels.append((sector, diff, xg, yg, xn, yn, xe, ye, *bootstrap_centroid_errors(images, xg, yg, 4400 + sector)))
print(f"median offset {np.median(offsets):.3f} pix, maximum {np.max(offsets):.3f} pix")

limit = max(np.nanpercentile(np.abs(p[1]), 99.0) for p in panels)
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.3))
for row, (sector, diff, xg, yg, xn, yn, xe, ye, xi, yi) in enumerate(panels):
    for column in (0, 1):
        axis = axes[row, column]
        image = axis.imshow(diff, origin="lower", cmap="cividis", norm=Normalize(-limit, limit), interpolation="nearest")
        axis.scatter(xg, yg, marker="*", s=180, facecolor="#00e5ff", edgecolor="black", linewidth=0.8, zorder=6,
                     label="Target (red giant)")
        axis.scatter(xn, yn, marker="o", s=115, facecolor="none", edgecolor="#ff4fd8", linewidth=2.2, zorder=7,
                     label="Gaia DR3 neighbour")
        axis.errorbar(xe, ye, xerr=[[xe - xi[0]], [xi[1] - xe]], yerr=[[ye - yi[0]], [yi[1] - ye]], fmt="x", markersize=11,
                      color="#ff2b2b", markeredgewidth=2.5, elinewidth=1.5, capsize=2.5, zorder=8, label="Eclipse centroid")
        axis.set_xlabel("TPF column (pixel)")
    axes[row, 0].set_ylabel(f"Sector {sector}\nTPF row (pixel)")
    axes[row, 1].set_ylabel("TPF row (pixel)")
    axes[row, 1].set_xlim(xg - 0.65, xg + 0.65)
    axes[row, 1].set_ylim(yg - 0.65, yg + 0.65)
    axes[row, 1].grid(color="white", alpha=0.7, linewidth=0.8)
handles, labels = axes[0, 1].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.985))
fig.subplots_adjust(left=0.10, right=0.88, bottom=0.09, top=0.88, wspace=0.27, hspace=0.30)
fig.colorbar(image, cax=fig.add_axes((0.91, 0.14, 0.022, 0.68)), label=r"Lost flux (e$^-$ s$^{-1}$)")
(HERE / "figures").mkdir(exist_ok=True)
for e in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"localisation.{e}", dpi=300, bbox_inches="tight")
