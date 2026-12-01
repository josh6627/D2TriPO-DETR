# Weekly log

Week: 2026-W48 (November 23–29, 2026)

## Carry forward

- The ten-epoch run reported no class-2 predictions. User-pasted final test evaluations now report class-2 F1 34.55% for continuation (19/72 true edges recovered) versus 17.02% for ImageNet-only initialization (8/72). Validation checkpoint selection remains pending; class imbalance is a plausible contributor, not an established cause.
- User-provided Turing logs confirm `/home/jchu/D2TriPO-DETR`, `data/proximity_dataset`, Conda environment `/home/jchu/.conda/envs/d2tripo`, and a completed two-epoch trial on an L40S with PyTorch 2.5.1+cu124. Current source parity and transfer of the local ten-epoch checkpoint still need verification.
- Labeler freezes correlated with Intel graphics-engine reset failures; a controlled kernel comparison remains unresolved. Original evidence and project backups are under `results/`.
- Prior entries are preserved in `archive/2026-W47.md`. Existing local modifications may be uncommitted; check Git state before transferring source.

## 2026-11-29 — Longer Turing continuation setup

- Verified the local proximity checkpoint has ten completed epochs, three-class heads, 43 matching classes, optimizer rates 1e-5/1e-6, and an already-stepped 80-epoch scheduler. Prepared a documented continuation to 200 total epochs without head or LR reset.
- Made checkpoint retention configurable: latest every epoch, numbered copies at the requested interval and final epoch; default 1 preserves existing behavior. Proposed long-run interval 10 avoids archiving approximately 818 MB every epoch.
- Validation: six checkpoint/resume/adjacency-weight tests passed; submission arguments match checkpoint model/class settings, shell syntax and whitespace checks passed. Changes remain local and uncommitted.
- User will execute cluster commands. Remote paths/environment and transfers still need verification; no Turing login, upload, or submission performed. Turing documentation supports the proposed short-partition allowance under 24 hours.

## 2026-11-29 — Identify existing Turing trial and environment

- Read user-pasted cluster output: `proximity_checkpoints/checkpoint0054.pth` is the binary initialization checkpoint; `proximity-trial-20261118-225342` was configured for two epochs and contains numbered epochs 0/1 and latest state. The local ten-epoch checkpoint is separate.
- Prior cluster job 2538123 ran with `/home/jchu/.conda/envs/d2tripo`, PyTorch 2.5.1+cu124, and an L40S. Dataset is already at `data/proximity_dataset`; no dataset transfer is required.
- Trial logs show the older main adjacency warmup (zero main loss, active auxiliary adjacency losses). Prepared commands to sync only main.py, engine.py and util/training_state.py plus the local ten-epoch checkpoint, then resume toward 200 epochs with warmup disabled and ten-epoch archive retention.
- User executes all cluster operations. No upload, remote code update or submission has been confirmed.

## 2026-11-29 — Fresh task initialization comparison

- User chose an ImageNet-pretrained backbone with fresh transformer, detection, and relationship layers. Verified checkpoint omission plus the batch script's `--no-pred-train` supports this without model changes; stem/layer1 remain frozen.
- Added a separate 200-epoch Turing command to `scripts/README_turing.md`, using `data/proximity_dataset`, a unique output directory, and starting rates 1e-4/1e-5. Documented the learning-rate comparison caveat and validation-based checkpoint selection.
- Validation: shell syntax and current training parser accepted the command; confirmed local split counts 343/42/101. Documentation/log edits are uncommitted; no training was launched here.
- Next: user submits the separate job and compares class-2 validation metrics and detection quality against continuation; runtime and performance remain unmeasured.

## 2026-11-29 — Turing training progress review

- User reported jobs 2611759 and 2611898 running. Parsed their latest metrics: continuation completed 109 epochs, fresh task training 98; latest epoch times were 77 and 69 seconds respectively, projecting about two hours remaining each if maintained.
- Continuation currently has lower validation total loss (6.466 versus 9.730) and main adjacency loss (0.882 versus 0.956). Both show large train/validation adjacency-loss gaps; single snapshots do not establish an overfitting trend or class-2 performance.
- Verified `test_*` training-log fields use the validation loader; learning rates match the first scheduled decay. No training/model changes made. Next: finish runs, review validation history, and measure per-class relationship precision/recall/F1 before final test comparison.

## 2026-11-29 — Match evaluation relationship styling to labeler

- Updated the shared prediction renderer: overlap/stacking uses solid purple (#e0aaff); grasp obstruction uses dashed orange (#ffad42, 7/4 pattern), matching the labeler's colors and line width. Legacy untyped edges default to class 1.
- Evaluation images now include a colored style legend and matching relationship-list text. Labeler code and evaluation scoring remain unchanged; edits are in the working tree, uncommitted.
- Validation: all 14 existing evaluation tests passed; synthetic pixel checks verified colors, dash gaps, and legacy defaults. Visually inspected a mixed-class evaluation preview under `/tmp`.
- Re-run evaluation to regenerate saved images; no checkpoint inference or dataset evaluation was performed for this styling change.

## 2026-11-29 — Increase exported arrow visibility

- Increased prediction arrow shafts from 2 to 6 pixels and enlarged arrowheads; scaled orange dashes to 14/8 for visibility while retaining the purple-solid/orange-dashed convention.
- Rendered and visually checked both styles; whitespace validation passed. Labeler code remains unchanged; edits are uncommitted.
- Re-run evaluation to apply the thicker arrows to exported images.

## 2026-11-29 — Compare final test evaluations

- User-pasted evaluations completed all 101 test images without failures. Continuation achieved class-aware edge F1 66.48%, stacking F1 80.99%, obstruction F1 34.55%; ImageNet-only initialization achieved 51.57%, 66.07%, 17.02% respectively.
- Missing objects were 30 versus 62; box-only edge F1 was 68.18% versus 52.83%. The performance gap persists when object classes are ignored.
- Both final models predict correct class-2 edges (19 versus 8 of 72), improving on the previously reported zero-prediction ten-epoch result. This does not isolate training duration or initialization as the cause; recipes also differ in learning rates.
- No model changes or new inference performed. Next: select checkpoints using validation metrics; avoid tuning against the already inspected test set.
