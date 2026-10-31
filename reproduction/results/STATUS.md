# Experiment status

Generated from persisted evidence; pending means no completed full-run report.

## Official pretrained checkpoint validation

| Model | Common mean word accuracy | Pooled CER | Evaluated images |
| --- | ---: | ---: | ---: |
| tiny | 94.7559% | 1.5504% | 7248 |
| base | 96.5939% | 1.0856% | 7248 |

These are evaluations of downloaded official weights, not models trained here.

## Student experiments

| Method | Stage 1 | Stage 2 | Full evaluation |
| --- | --- | --- | --- |
| none | complete (20 epochs) | started; inspect console.log | pending |
| kd | started; inspect console.log | pending | pending |
| rld | started; inspect console.log | pending | pending |
| skd | pending | pending | pending |
| rld_skd | pending | pending | pending |

All five two-stage smoke runs: PASS.
Smoke runs use 5 optimizer steps per stage and partial evaluation; no final accuracy claim.

User innovation: intentionally unimplemented.

## Completed model comparisons

Official rows use pretrained weights; student rows appear only after full training and evaluation.

| Model | Condition | Common word accuracy | Common CER | Union14M accuracy | OST accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| official-tiny | blur | 92.527% | 2.258% | — | — |
| official-tiny | clean | 94.756% | 1.550% | 78.913% | 67.653% |
| official-tiny | dark | 94.220% | 1.658% | — | — |
| official-tiny | noise | 89.380% | 3.525% | — | — |
| official-base | blur | 95.416% | 1.451% | — | — |
| official-base | clean | 96.594% | 1.086% | 86.166% | 80.070% |
| official-base | dark | 96.148% | 1.190% | — | — |
| official-base | noise | 92.889% | 2.317% | — | — |
