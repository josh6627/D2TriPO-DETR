# Weekly log

Week: 2026-W48 (November 23–29, 2026)

## Carry forward

- The ten-epoch proximity run reported no class-2 predictions; longer training and class-specific validation remain pending. Class imbalance is a plausible contributor, not an established cause.
- Turing source/data/environment availability and CUDA extensions have not been verified remotely.
- Labeler freezes correlated with Intel graphics-engine reset failures; a controlled kernel comparison remains unresolved. Original evidence and project backups are under `results/`.
- Prior entries are preserved in `archive/2026-W47.md`. Existing local modifications may be uncommitted; check Git state before transferring source.

## 2026-11-29 — Longer Turing continuation setup

- Verified the local proximity checkpoint has ten completed epochs, three-class heads, 43 matching classes, optimizer rates 1e-5/1e-6, and an already-stepped 80-epoch scheduler. Prepared a documented continuation to 200 total epochs without head or LR reset.
- Made checkpoint retention configurable: latest every epoch, numbered copies at the requested interval and final epoch; default 1 preserves existing behavior. Proposed long-run interval 10 avoids archiving approximately 818 MB every epoch.
- Validation: six checkpoint/resume/adjacency-weight tests passed; submission arguments match checkpoint model/class settings, shell syntax and whitespace checks passed. Changes remain local and uncommitted.
- User will execute cluster commands. Remote paths/environment and transfers still need verification; no Turing login, upload, or submission performed. Turing documentation supports the proposed short-partition allowance under 24 hours.
