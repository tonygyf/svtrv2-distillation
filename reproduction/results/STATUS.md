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
| none | pending | pending | pending |
| kd | pending | pending | pending |
| rld | pending | pending | pending |
| skd | pending | pending | pending |
| rld_skd | pending | pending | pending |

All five two-stage smoke runs: PASS.
Smoke runs use 5 optimizer steps per stage and partial evaluation; no final accuracy claim.

User innovation: intentionally unimplemented.
