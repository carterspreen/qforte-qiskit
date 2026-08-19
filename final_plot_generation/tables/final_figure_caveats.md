# Final Figure Caveats

- All final figures reuse existing notebook 03 and assembled hardware data; no sweeps or QPU jobs are rerun.
- Hardware jobs measured C0 through C3, so hardware C4 errors are not plotted.
- The Nd=6 hardware point used a reduced stochastic allocation, Nw=388 and Nmfe=200; Nd=1,2,4,8 production qDRIFT points used Nw=500 and Nmfe=200.
- The hardware qDRIFT points have lower overlap and correlation error than the full Trotter hardware point, but these correlations are still not accurate enough to claim robust final UQK energies.
