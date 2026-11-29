# Weekly log

Week: 2026-W48 (November 23–29, 2026)

## Carry forward

- The ten-epoch proximity run reported no class-2 predictions; longer training and class-specific validation remain pending. Class imbalance is a plausible contributor, not an established cause.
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
