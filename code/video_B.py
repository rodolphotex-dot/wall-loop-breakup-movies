#!/usr/bin/env python3
"""Movies and figure panel of the breakup of the wall loop, from the runs of campanhas/video_B/skyrmion_video.c.

Each run folder has ligint_<sweep>.dat (crossed-polarizer intensity of skyrmion.c, averaged over 100 sweeps, rows j and
columns i), uz_<sweep>.dat (max over the layers of |n_z|, current state) and energia.dat.

  wall  : fraction of the loop covered by the wall, per frame (72 sectors; a sector is covered when the smoothed
          max_z |n_z| exceeds 0.7 somewhere in 0.6 L < r < 1.4 L), and onset of the breakup.
  movie : one mp4 per run (gray texture, sweep counter); --fps frames per second, --tmax last sweep.
  panel : figure with a row of textures per run at the sweeps given with --times (one list per run).

  python3 analise/video_B.py movie <run_dir> --label "..." --out <file.mp4>
  python3 analise/video_B.py panel <run_dir> [<run_dir> ...] --labels ... --times "0,2000,..." ... --out fig.png
"""
import argparse
import glob
import os
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

L = 45
NSEC = 72


def frames(run, kind="ligint"):
    fs = glob.glob(os.path.join(run, f"{kind}_*.dat"))
    return sorted((int(re.search(r"_(\d+)\.dat$", f).group(1)), f) for f in fs)


def cover(uz):
    """Fraction of the 72 sectors with wall (smoothed max_z |n_z| > 0.7 in 0.6 L < r < 1.4 L)."""
    u = gaussian_filter(uz, 1.0, mode="wrap")
    ny, nx = u.shape
    y, x = np.indices(u.shape)
    dx, dy = x - nx // 2, y - ny // 2
    r = np.hypot(dx, dy)
    sec = ((np.degrees(np.arctan2(dy, dx)) % 360) // (360 / NSEC)).astype(int)
    m = (r > 0.6 * L) & (r < 1.4 * L)
    hit = np.zeros(NSEC, bool)
    np.logical_or.at(hit, sec[m], u[m] > 0.7)
    return hit.mean()


def wall(run):
    out = [(s, cover(np.loadtxt(f))) for s, f in frames(run, "uz")]
    onset = next((s for s, c in out if c < 1), None)
    return out, onset


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def gray(li, vmax, scale):
    a = np.clip(np.flipud(li) / vmax, 0, 1)  # y up, as in the panel (origin lower)
    im = Image.fromarray((255 * a).astype(np.uint8), "L")
    return im.resize((li.shape[1] * scale, li.shape[0] * scale), Image.BICUBIC)


def movie(a):
    fr = [x for x in frames(a.run) if a.tmax is None or x[0] <= a.tmax]
    vmax = np.percentile(np.loadtxt(fr[len(fr) // 2][1]), 99.5)
    tmp = tempfile.mkdtemp()
    f1, f2 = font(22), font(18)
    for n, (s, f) in enumerate(fr):
        im = gray(np.loadtxt(f), vmax, a.scale).convert("RGB")
        w, h = im.size
        canvas = Image.new("RGB", (w, h + 40), "white")
        canvas.paste(im, (0, 40))
        d = ImageDraw.Draw(canvas)
        d.text((8, 8), a.label, fill="black", font=f2)
        txt = f"{s:6d} MCC"
        d.text((w - 8 - d.textlength(txt, font=f1), 6), txt, fill="black", font=f1)
        canvas.save(os.path.join(tmp, f"f{n:05d}.png"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(tmp, "f%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out], check=True)
    for f in glob.glob(os.path.join(tmp, "*.png")):
        os.remove(f)
    os.rmdir(tmp)
    print("wrote", a.out, len(fr), "frames")


def panel(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})
    times = [[int(x) for x in t.split(",")] for t in a.times]
    ncol = max(len(t) for t in times)
    fig, ax = plt.subplots(len(a.runs), ncol, figsize=(1.75 * ncol, 1.85 * len(a.runs)), squeeze=False)
    for i, (run, lab, ts) in enumerate(zip(a.runs, a.labels, times)):
        fr = dict(frames(run))
        vmax = np.percentile(np.loadtxt(fr[min(fr)]), 99.5)
        for j in range(ncol):
            x = ax[i, j]
            x.set_xticks([])
            x.set_yticks([])
            if j >= len(ts):
                x.axis("off")
                continue
            s = min(fr, key=lambda k: abs(k - ts[j]))
            x.imshow(np.loadtxt(fr[s]), cmap="gray", vmin=0, vmax=vmax, origin="lower", interpolation="bicubic")
            x.set_title(f"{s} MCC", fontsize=9, pad=2)
            if j == 0:
                x.set_ylabel(lab, fontsize=9)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.4)
    fig.savefig(a.out, dpi=200)
    print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["wall", "movie", "panel"])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--label", default="")
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--times", nargs="*", default=[])
    ap.add_argument("--out")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--tmax", type=int, help="movie: last sweep")
    a = ap.parse_args()
    if a.mode == "wall":
        for run in a.runs:
            out, onset = wall(run)
            print(run, "onset", onset, " ".join(f"{s}:{c:.2f}" for s, c in out[:: max(1, len(out) // 40)]))
    elif a.mode == "movie":
        a.run = a.runs[0]
        movie(a)
    else:
        panel(a)


if __name__ == "__main__":
    main()
