# Hardware UQK Preliminary Error Summary

Reference: exact-trotter local statevector overlap matrix

```text
notebooks/diatomic_h2_sto_3g/experiments/uqk_overlap_hyperparameters/S_reference/
diatomic_h2_sto_3g_S_reference_exact_trotter_backend_local_noiseless_statevector_M_4_dt_0p1_uqk_overlap_matrix.npz
```

Errors below are computed as:

- dS_F = Frobenius norm of `S_reference - S_hardware`
- rel_dS_F = dS_F divided by the Frobenius norm of `S_reference`
- abs_dCk = complex magnitude of `Ck_reference - Ck_hardware`

The current hardware workflows measured correlation powers `k = 1, 2, 3`.
The exact reference contains `C4`, but the hardware artifacts do not, so `C4`
is listed as `n/a`.

## Overlap Matrix Error

| Run | Backend | Mode | Nd | Nw | Nmfe | Nk | dS_F | rel_dS_F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| production | ibm_miami | standard |  |  | 10000 |  | 4.94806 | 1.23761 |
| production | ibm_miami | stochastic | 1 | 500 | 200 | 100000 | 1.32038 | 0.330255 |
| production | ibm_miami | stochastic | 2 | 500 | 200 | 100000 | 1.01293 | 0.253354 |
| production | ibm_miami | stochastic | 4 | 500 | 200 | 100000 | 1.00039 | 0.250219 |
| nd4_only | ibm_berlin | stochastic | 4 | 500 | 200 | 100000 | 1.00241 | 0.250724 |
| nd6_reduced | ibm_berlin | stochastic | 6 | 388 | 200 | 77600 | 1.06356 | 0.266017 |
| nd8_only | ibm_berlin | stochastic | 8 | 500 | 200 | 100000 | 1.37950 | 0.345041 |
| dry_run | ibm_miami | standard |  |  | 1024 |  | 3.20880 | 0.802587 |
| dry_run | ibm_miami | stochastic | 1 | 5 | 512 | 2560 | 1.75075 | 0.437898 |

## Correlation Error Magnitudes

| Run | Backend | Mode | Nd | abs_dC1 | abs_dC2 | abs_dC3 | abs_dC4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| production | ibm_miami | standard |  | 1.33635 | 1.53679 | 1.46992 | n/a |
| production | ibm_miami | stochastic | 1 | 0.207456 | 0.403222 | 0.646079 | n/a |
| production | ibm_miami | stochastic | 2 | 0.194459 | 0.312314 | 0.452202 | n/a |
| production | ibm_miami | stochastic | 4 | 0.241109 | 0.300204 | 0.381771 | n/a |
| nd4_only | ibm_berlin | stochastic | 4 | 0.249687 | 0.294785 | 0.376283 | n/a |
| nd6_reduced | ibm_berlin | stochastic | 6 | 0.269415 | 0.314749 | 0.386897 | n/a |
| nd8_only | ibm_berlin | stochastic | 8 | 0.376785 | 0.414156 | 0.427270 | n/a |
| dry_run | ibm_miami | standard |  | 0.523752 | 1.09491 | 1.38838 | n/a |
| dry_run | ibm_miami | stochastic | 1 | 0.256888 | 0.545244 | 0.860233 | n/a |

## Preliminary Takeaway

For the production-scale hardware runs collected so far, shallow stochastic
qDRIFT evolution gives substantially lower overlap-matrix and correlation
errors than the full Trotter hardware run on `ibm_miami`.

The strongest current stochastic points are:

| Run | Backend | Nd | dS_F | rel_dS_F |
| --- | --- | --- | --- | --- |
| production | ibm_miami | 4 | 1.00039 | 0.250219 |
| nd4_only | ibm_berlin | 4 | 1.00241 | 0.250724 |
| production | ibm_miami | 2 | 1.01293 | 0.253354 |

The `Nd=4` result is notably consistent across the original `ibm_miami`
production run and the follow-up `ibm_berlin` run.

The reduced `Nd=6` point on `ibm_berlin` has `dS_F = 1.06356`, which is worse
than the two `Nd=4` hardware points but clearly better than the `Nd=8` point.
This is consistent with the current depth/noise falloff story, with the caveat
that the `Nd=6` run used fewer stochastic instances (`Nw = 388`) than the
`Nd=4` and `Nd=8` runs (`Nw = 500`).
