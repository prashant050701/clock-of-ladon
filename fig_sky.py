from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.visualization import AsinhStretch, ImageNormalize, ManualInterval
from astropy.wcs import WCS
from matplotlib.patches import Circle

HERE = Path(__file__).parent
TESS_PIX = 21.0
RA0, DEC0 = 292.978444990, 69.271978544
NEIGHBOUR = 2261505172760378624
TPF = (HERE / "data" / "mastDownload" / "HLSP" / "hlsp_tess-spoc_tess_phot_0000000259237597-s0056_tess_v1_tp"
       / "hlsp_tess-spoc_tess_phot_0000000259237597-s0056_tess_v1_tp.fits")
plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "dejavuserif"})

h = fits.open(HERE / "data" / "ps1_g.fits")[0]
img = h.data.astype(float)
w = WCS(h.header)
vmax = np.nanpercentile(img, 99.7)
img = np.where(np.isnan(img), vmax, img)
norm = ImageNormalize(img, interval=ManualInterval(np.nanpercentile(img, 20), vmax), stretch=AsinhStretch(0.02))
ny, nx = img.shape
x0, y0 = w.world_to_pixel_values(RA0, DEC0)
scale = abs(h.header.get("CDELT2", w.pixel_scale_matrix[1, 1])) * 3600
ext = [(-x0 - 0.5) * scale, (nx - x0 - 0.5) * scale, (-y0 - 0.5) * scale, (ny - y0 - 0.5) * scale]
fig, ax = plt.subplots(figsize=(3.0, 3.0))
ax.imshow(img, origin="lower", cmap="gray_r", norm=norm, extent=[-ext[0], -ext[1], ext[2], ext[3]])

g = Table.read(HERE / "data" / "gaia_field.ecsv")
dx = (g["ra"] - RA0) * np.cos(np.radians(DEC0)) * 3600
dy = (g["dec"] - DEC0) * 3600
ax.plot(0, 0, marker="*", ms=11, mfc="#00C8FF", mec="k", mew=0.6, ls="none", zorder=5)
m = np.asarray(g["source_id"]) == NEIGHBOUR
ax.plot(dx[m], dy[m], marker="o", ms=7, mfc="none", mec="#FF4FD8", mew=1.2, ls="none", zorder=5)
ax.add_patch(Circle((0, 0), 1.5 * TESS_PIX, fc="none", ec="#999933", lw=0.9, ls="--", zorder=4))
tpf = fits.open(TPF)
tw = WCS(tpf[2].header)
tny, tnx = tpf[2].data.shape
lines = [(np.full(50, i - 0.5), np.linspace(-0.5, tny - 0.5, 50)) for i in range(tnx + 1)]
lines += [(np.linspace(-0.5, tnx - 0.5, 50), np.full(50, j - 0.5)) for j in range(tny + 1)]
for xs, ys in lines:
    ra, dec = tw.pixel_to_world_values(xs, ys)
    ax.plot((ra - RA0) * np.cos(np.radians(DEC0)) * 3600, (dec - DEC0) * 3600, color="#882255", lw=0.4, alpha=0.7, zorder=3)
ax.plot([95, 95 - TESS_PIX], [-105, -105], color="k", lw=1.5)
ax.text(95 - TESS_PIX / 2, -101, "1 TESS pixel", ha="center", va="bottom", fontsize=6.5)
ax.set_xlim(120, -120); ax.set_ylim(-120, 120)
ax.set_xlabel(r"$\Delta\alpha\cos\delta$ [arcsec]")
ax.set_ylabel(r"$\Delta\delta$ [arcsec]")
ax.text(0.03, 0.97, "Pan-STARRS1 $g$", transform=ax.transAxes, va="top", fontsize=7)
ax.annotate("", (0.93, 0.80), (0.93, 0.95), xycoords="axes fraction", arrowprops=dict(arrowstyle="<-", lw=0.8))
ax.text(0.93, 0.96, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=7)
ax.annotate("", (0.78, 0.80), (0.93, 0.80), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=0.8))
ax.text(0.76, 0.80, "E", transform=ax.transAxes, ha="right", va="center", fontsize=7)
ax.tick_params(direction="in", which="both", top=True, right=True)
fig.tight_layout(pad=0.2)
(HERE / "figures").mkdir(exist_ok=True)
for e in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"sky_ps1.{e}", dpi=300, bbox_inches="tight")
