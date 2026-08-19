# Plot 1 Energy Follow-Up Notes

The exact-trotter statevector correlations give a projected UQK energy of -1.10111791 hartree, compared with FCI -1.10115033 hartree (absolute error 3.242e-05 hartree).

The finite-shot standard-overlap files are intentionally not plotted as an energy convergence panel here. The exact H2 overlap matrix is almost rank deficient, with the physically useful subspace sitting next to very small overlap eigenvalues. Small MFE shot noise therefore produces phase-wrapped or spurious roots in the naive 4D projected unitary GEP unless a stabilization or root-selection protocol is chosen deliberately.

Plot 1 therefore shows the robust intermediate quantity, the overlap-matrix error. The diagnostic roots below are retained in the table to make the issue transparent.

| Nmfe | rel dS_F | retained rank | S condition | closest-root error | lowest-root error |
| --- | --- | --- | --- | --- | --- |
| 1000 | 0.0127 | 2 | 3559.549 | 0.1054 | 17.8939 |
| 10000 | 0.0059 | 3 | 3816.649 | 0.0558 | 0.0558 |
| 100000 | 0.0031 | 4 | 2.987e+05 | 0.0502 | 0.0502 |
| 1000000 | 7.0018e-04 | 2 | 8.924e+05 | 0.0411 | 4.1288 |
