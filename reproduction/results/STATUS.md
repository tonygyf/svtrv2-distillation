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
| none | complete (20 epochs) | complete (20 epochs) | complete |
| kd | complete (20 epochs) | complete (20 epochs) | complete |
| rld | complete (20 epochs) | complete (20 epochs) | complete |
| skd | complete (20 epochs) | complete (20 epochs) | complete |
| rld_skd | complete (20 epochs) | complete (20 epochs) | complete |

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
| none | blur | 93.324% | 2.130% | 70.607% | 64.094% |
| none | clean | 94.772% | 1.568% | 79.394% | 68.253% |
| none | dark | 94.502% | 1.627% | 78.377% | 68.398% |
| none | noise | 89.606% | 3.344% | 72.487% | 61.175% |
| kd | blur | 93.122% | 2.128% | 71.324% | 64.197% |
| kd | clean | 94.552% | 1.550% | 80.208% | 68.005% |
| kd | dark | 94.374% | 1.632% | 79.216% | 68.315% |
| kd | noise | 89.910% | 3.264% | 73.158% | 61.258% |
| rld | blur | 92.818% | 2.199% | 70.701% | 62.521% |
| rld | clean | 94.558% | 1.586% | 78.957% | 67.074% |
| rld | dark | 94.055% | 1.663% | 78.067% | 67.550% |
| rld | noise | 89.553% | 3.333% | 72.118% | 60.700% |
| skd | blur | 90.768% | 2.853% | 64.186% | 56.788% |
| skd | clean | 93.336% | 1.913% | 72.722% | 61.341% |
| skd | dark | 92.863% | 2.043% | 71.774% | 63.038% |
| skd | noise | 86.736% | 4.153% | 65.780% | 55.526% |
| rld_skd | blur | 92.156% | 2.526% | 66.892% | 57.947% |
| rld_skd | clean | 93.651% | 1.745% | 75.191% | 62.955% |
| rld_skd | dark | 93.292% | 1.885% | 74.465% | 63.990% |
| rld_skd | noise | 88.167% | 3.798% | 68.166% | 56.829% |
