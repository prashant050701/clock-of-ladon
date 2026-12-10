# clock-of-ladon

Code for the fits and figures in the paper on the triple system TYC 4444-1116-1.

`data/` holds the eclipse times, eclipse depths and radial velocities (PST1 and Gaia DR4).
The other inputs are not included: TESS light curves and pixel files, MIST/MESA grids,
Gaia epoch astrometry, survey catalogues, the Pan-STARRS image and the ASAS-SN light curve.
Scripts look for them under `data/`.

Run order:

```
python eclipse_times.py
python fit_rv.py
python timing_fit.py
python ltte.py
python nbody.py
python giant.py
python seismology.py
python dnu.py
python profiles.py
python fit_two_eclipse.py
python light_fraction.py
python derive_physical.py
python colour.py
python joint_mcmc.py prep
python joint_mcmc.py run P1
python joint_mcmc.py run R1
python joint_mcmc.py run P2
python joint_mcmc.py run R2
python joint_mcmc.py summary
python figures.py
python fig_schematic.py
python fig_sky.py
python fig_localisation.py
python fig_gaia_astrometry.py
python fig_population.py
python asassn.py
```

Fit results go to `results/`, figures to `figures/`.
