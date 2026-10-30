# SVTRv2 OCR distillation protocol

This repository uses SVTRv2 as an experimental platform. RLD and SKD were
developed for classification; the OCR results here are explicitly CTC adaptations,
not reproductions of their CIFAR/ImageNet tables. No proposed novel loss is included.

## Sources

| Component | Primary source | Pinned revision |
| --- | --- | --- |
| SVTRv2 | https://github.com/Topdu/OpenOCR | 1ccfc6ee6161f7133b192e16af3a9265273997ba |
| RLD, ICCV 2025 | https://github.com/zju-SWJ/RLD | d54578fd77cd669d6209be4d05ae773bca4109b5 |
| SKD, CVPR 2026 | https://github.com/HyunJunSik/StreamLined | 17f42c65020ae97d6bbb0b07c8427685ba393bbb |
| Data | https://huggingface.co/datasets/topdu/OpenOCR-Data | recorded in results/data-manifest.json |

Papers: https://arxiv.org/abs/2411.15858 ;
https://openaccess.thecvf.com/content/ICCV2025/html/Sun_Knowledge_Distillation_with_Refined_Logits_ICCV_2025_paper.html ;
https://openaccess.thecvf.com/content/CVPR2026/html/Jeong_Streamlined_Knowledge_Distillation_CVPR_2026_paper.html .

Official Tiny and Base architectures/configs/weights come from the Drive folders
linked by the SVTRv2 README. Checkpoint SHA256s are in evaluation reports. Downloaded
official weights are evaluated before any student training. CTC-only inference
discards only the SGM decoder and strictly loads every encoder/CTC tensor.

## Fixed experiment design

Teacher: official pretrained SVTRv2-Base, eval mode, no gradients, unchanged BN buffers.
Subsequent stages also hash the complete teacher state before and after training
and reject any parameter/buffer change or teacher gradient. Already-running stage-1
processes predate this added full-run hash check; their legacy `teacher_unchanged=false`
completion field denotes an unperformed end-to-end hash check, not an observed
teacher mutation. Their freeze/eval path is the same one validated in smoke tests.
Student: SVTRv2-Tiny; all five methods use the same random initialization, seed 42,
data order, augmentations, optimizer, and budget. Stage 1 trains CTC for 20 epochs;
stage 2 adds the original SGM and trains 20 epochs. Stage 2 explicitly transfers
both encoder and CTC weights across the changed decoder key prefix. Stage 1 uses
the official maximum aspect ratio 4; stage 2 uses 12. Final comparison uses the
last checkpoint after the fixed budget, avoiding selection of an improved test score.

Training data: all five official Union14M-L-Filtered LMDBs. Test data is never used
as training data. The official trainer also reports the Common benchmarks during
training, matching its normal workflow. This is one seed; multi-seed statistical
claims require additional runs. The pretrained teacher has already seen the training
corpus, as expected for offline distillation.

Each process uses one RTX 6000D and the official MSR/FRM/SGM code. The nominal
batch size is 1024 (long aspect-ratio buckets may be smaller, as in the upstream
sampler), matching the official four-GPU global batch on one large-memory GPU.
Both stages use peak learning rate 0.00065, AdamW, weight decay 0.05, OneCycleLR with 1.5 epoch
warmup, bfloat16 autocast, gradient clipping at 5, no external experiment logging.
These are single-GPU adaptations, not the paper's exact four-GPU environment;
in particular, BN sees a larger per-device batch. Twelve training data-loader
workers per process reduce the measured CPU bottleneck. A real-data batch-1024
CTC+SGM/RLD+SKD preflight passed, with peak allocation about 34.4 GB. Initial
batch-256 throughput preflight logs are retained separately from full experiments.
The new launcher supplies deterministic sampler seeds because upstream otherwise
calls random.seed(None). All student methods reset RNG after teacher construction.

| ID | Method | Objective added to unchanged original CTC or CTC+SGM loss |
| --- | --- | --- |
| A | none | none |
| B | kd | temperature-4 KL |
| C | rld | RLD sample confidence + masked correlation |
| D | skd | temperature-4 KL + SKD direction loss |
| E | rld_skd | RLD + SKD direction loss (no duplicate KL) |
| F | user's innovation | intentionally left unimplemented |

Distillation weight is 1; ramp from zero to full weight over the first epoch of
each stage. RLD uses author defaults alpha=1, beta=8, alpha-temperature=1,
temperature=4, no logit standardization. These unsearched transfer hyperparameters
establish runnable controls; they do not guarantee a performance improvement.

## CTC adaptation

Both networks receive the SAME normalized MSR image and have stride 4. Time and
class dimensions must match exactly; mismatches fail instead of interpolating.
The vocabulary is the official English symbol dictionary, 94 characters plus blank.
Teacher logits are captured before its eval-mode softmax by a linear-layer hook;
teacher probabilities are never accidentally fed through softmax a second time.

For every training image, a batched Viterbi CTC forced alignment uses the frozen
teacher logits and the ground-truth transcript. Valid transitions include staying,
advancing once, and advancing twice only when labels differ and the target is
nonblank. This preserves repeated letters and their separating blanks. Impossible
alignments are excluded from distillation, matching the upstream zero_infinity CTC
policy; SGM supervision remains available. Their fraction is logged as
distill_coverage. A failure on an otherwise feasible alignment raises an error.
Padding in the label tensor is excluded by transcript length.

KD and RLD operate on aligned frames. Within each image, text-frame loss and
blank-frame loss are averaged separately and receive equal weight; the batch then
averages images. This explicit blank policy prevents blank frequency dominating.
RLD's SC/MC equations match the author implementation, with a numerical log clamp
for saturated probabilities. All-masked correlation rows give zero MC, matching
the finite -1e9 author mask.

SKD relation vectors are pooled per IMAGE over GT-aligned nonblank frames, and
the blank channel is excluded. The resulting B x 94 vectors form a B x B Gram
matrix after L2 normalization. This avoids an enormous matrix over B*T frames
and avoids comparing unrelated time positions across different words. The covariance
uses unbiased sample normalization; lambda=0.1; Cholesky and a triangular solve
implement the paper's Mahalanobis distance. B=1 has zero direction loss. FP32 is
used for log probabilities and covariance operations outside autocast.

### SKD paper/code discrepancy

The paper equations and Algorithm 1 use unscaled normalized-logit Gram matrices,
and KL + direction loss. Official `Distiller/SKD.py` and `mdistiller/distillers/SKD.py`
divide the Gram by class count and multiply already-reduced scalar losses by
confidence masks. Those masks therefore rescale the scalar loss rather than
selecting samples/classes. This implementation follows the PAPER for the SKD
experiment. Its numerical test separately verifies the official-code variant by
setting gram_scale=C; value and gradient agree. This choice is recorded rather
than silently mixing the implementations.

## Evaluation and evidence

Common: CUTE80, IC13_857, IC15_1811, IIIT5k, SVT, SVTP (7248 images).
Extended: seven Union14M benchmark subsets and OST weak/heavy. Official test
preprocessing applies the upstream length/charset filter and multi-size resizing.
Reports include actual evaluated and dataset sample counts; full evaluation asserts
complete coverage. Primary word accuracy and CER normalize to lowercase ASCII
letters/digits, following the official RecMetric convention. Strict word accuracy
is also reported. CER is total edit operations / total reference characters;
it is not 1 minus normalized edit distance. Common average is unweighted across
the six datasets; individual counts and metrics are always retained.

Corruption controls are applied AFTER official resizing in pixel space: dark
brightness factor 0.25, Gaussian noise sigma 0.1 clipped to [0,1], Gaussian blur
5x5 sigma 1.5. They are deterministic at seed 42 and shared across methods. They
are synthetic stress tests, not a substitute for a real low-light dataset.

Latency is FP32 model-only, CUDA synchronized, 10 warmups and 50 measured iterations,
32x128 inputs, batch 1 and 128; memory and parameter counts are included. It excludes
preprocessing and CTC decoding, and should not be compared directly to the paper's
hardware latency number. No change to student inference architecture is introduced.

`smoke-*` results are explicitly partial pipeline tests (5 steps per stage on 1%
of downloaded training data). They verify finite training, student update, frozen
teacher, two-stage transfer, save/reload and evaluation. They are NOT final accuracy
results. Only a successful full-suite-completed.json indicates all full runs finished.
