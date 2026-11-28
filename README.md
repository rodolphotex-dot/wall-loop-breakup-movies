# Breakup of a half-skyrmion wall loop: simulated textures

Supplemental movies of the manuscript *Elastic anisotropy and the breakup of half-skyrmion wall loops in patterned
nematic cells: a Monte Carlo study*.

The cell has a uniform planar substrate on top and a target-patterned substrate at the bottom (easy axis
α = π r / L), with thickness h = 15 and L = 45 lattice spacings, in a 136 × 136 box with periodic boundaries in x and
y. The elastic constants are those of 5CB, K1 : K2 : K3 = 1.59 : 1 : 2.10. Each frame is the intensity between crossed
polarizers along x and y (wavelength 545 nm), averaged over 100 Monte Carlo cycles (MCC), and one frame is written
every 100 MCC. The easy axis of the uniform substrate is along the horizontal axis.

**Watch the movies in the browser:** https://rodolphotex-dot.github.io/wall-loop-breakup-movies/

| ρ = 4 (healing) | ρ = 8 (breakup) | heating to 0.6 T_NI |
|---|---|---|
| ![](previews/healing_perturbation_rho4_5CB.gif) | ![](previews/breakup_perturbation_rho8_5CB.gif) | ![](previews/breakup_thermal_5CB_T060.gif) |

The previews above are reduced GIFs; the full-resolution files are in `movies/` (download with "View raw").

| movie | protocol |
|---|---|
| [`healing_perturbation_rho4_5CB.mp4`](movies/healing_perturbation_rho4_5CB.mp4) | director randomized in a vertical cylinder of radius ρ = 4 on the wall, at 0.2 T_NI: the wall is restored |
| [`breakup_perturbation_rho8_5CB.mp4`](movies/breakup_perturbation_rho8_5CB.mp4) | the same with ρ = 8: the wall breaks, and its two ends run along the loop, leaving a pair of disclination lines |
| [`breakup_thermal_5CB_T060.mp4`](movies/breakup_thermal_5CB_T060.mp4) | loop heated at once from 0.2 to 0.6 T_NI: after a waiting time, the wall breaks at one point and is converted into lines |

![Textures](textures.png)

## How the movies were made

* The initial states are the relaxed (or perturbed) wall loops of the paper, obtained with the McLics package.
* The breakup is simulated with `code/skyrmion_video.c`: Metropolis Monte Carlo with the Gruhn–Hess–Romano–Luckhurst
  (GHRL) pair potential, fixed plates carrying the easy axes, coupled to the adjacent layers with weight 10.
  Compile with `gcc -O2 -fopenmp skyrmion_video.c -lgsl -lgslcblas -lm -o skyrmion_video`; the usage is in the header.
* The frames and movies are drawn with `code/video_B.py` (Python 3, numpy, scipy, Pillow, matplotlib and ffmpeg).
