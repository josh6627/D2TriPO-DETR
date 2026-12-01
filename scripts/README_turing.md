# Training on WPI Turing

`train_turing.sbatch` runs this repository on one GPU through Slurm. Defaults:
6 CPU cores, 32 GB host RAM, 12 hours on `short`, batch size 1, 4 data workers,
AMP, offline W&B, and no legacy machine-specific pretrained path. Learning
rates and epoch count otherwise come from `main.py`; specify them per run.
Submit from the repository root on Turing.

## Prepare once

1. Obtain Turing access, then transfer the intended source snapshot, exported
   dataset, and checkpoint to storage accessible from compute nodes. Datasets
   and weights are ignored by Git and must be transferred separately. A clone
   excludes uncommitted source changes. Keep a dedicated run checkout unchanged
   while jobs run.
2. Create a Linux Python environment on Turing with compatible CUDA-enabled
   PyTorch, torchvision, and `requirements.txt` dependencies. The main README
   gives a legacy Python 3.8 / PyTorch 1.13.1 / CUDA 11.6 recipe; requirements
   alone do not pin a reproducible compatible stack. Check `module avail cuda`
   and choose a toolkit compatible with your PyTorch build.
3. In an interactive **GPU compute allocation**, activate that environment,
   load the same CUDA module used for training, and build both extensions:

   ```bash
   sinteractive --partition=short --gres=gpu:1 --cpus-per-task=6 --mem=32G --time=0-01:00:00
   module load cuda  # or your chosen versioned module
   source /absolute/path/to/venv/bin/activate
   # From the repository root:
   (cd models/dab_deformable_detr/ops && python setup.py build install)
   (cd cuda_op && python setup.py build install)
   (cd models/dab_deformable_detr/ops && python test.py)
   ```

   The deformable attention build requires a visible GPU. Rebuild or set an
   appropriate `TORCH_CUDA_ARCH_LIST` if subsequent jobs use different GPU
   architectures. Keep toolkit/compiler/PyTorch versions consistent. Do not
   copy workstation binaries. The torchvision backbone may download pretrained
   ResNet weights on first use; populate its cache if compute internet is limited.

## Submit fine-tuning

All example paths are placeholders for paths **on Turing**. The dataset needs
`images`, `labels`, and `adj` directories with `train` and `val` splits, plus its
class registry and metadata. Export proximity annotations to a new dataset;
the labeler's `project.json` is not a training export.

```bash
cd /absolute/path/to/D2TriPO-DETR
export VENV_PATH=/absolute/path/to/venv
# Optional: export CUDA_MODULE=your/versioned/cuda/module
sbatch scripts/train_turing.sbatch \
  /absolute/path/to/exported_dataset \
  /absolute/path/to/checkpoints/turing-proximity \
  --pretrain_model_path /absolute/path/to/checkpoint0110.pth \
  --finetune_ignore class_embed adj_embed \
  --lr 1e-5 --lr_backbone 1e-6 --epochs 40
```

This example initializes the current **three-class adjacency branch** from a
binary checkpoint. `adj_embed` reinitializes adjacency layers; `class_embed`
reinitializes object/grasp classifiers for the new class registry. Omit either
keyword only if those weights match your architecture and class IDs. Dataset
metadata controls grasp supervision; add `--no-grasps` for boxes/relationships
training if needed. Without a checkpoint, task heads start fresh.

For Conda, load its module and activate before `sbatch`, leave `VENV_PATH`
unset, and export `PYTHON_BIN` as the absolute environment Python path (check
`which python`). `PROJECT_ROOT` overrides the repository location, which defaults
to `SLURM_SUBMIT_DIR`. Avoid `sbatch --export=NONE`; settings must reach the job.

## Fresh task training with an ImageNet backbone

To compare against the proximity checkpoint, keep the pretrained ImageNet
ResNet101 backbone and initialize the transformer, detector, and relationship
heads fresh. Omit both `--resume` and `--pretrain_model_path`. The batch script
already supplies `--no-pred-train`, disabling the legacy checkpoint loader.
No model code changes are needed. This is ImageNet-only initialization; the
backbone still uses FrozenBatchNorm and keeps its stem/layer1 frozen.

The current local export has 343 training, 42 validation, and 101 test images.
Use the same exported splits and class registry for both experiments. With the
existing Turing environment, submit from its repository root:

```bash
cd /home/jchu/D2TriPO-DETR
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate d2tripo
export PYTHON_BIN="$(command -v python)"

sbatch --job-name=proximity-fresh-200 \
  --partition=short --time=0-23:00:00 --gres=gpu:L40S:1 \
  scripts/train_turing.sbatch \
  data/proximity_dataset \
  checkpoints/proximity-imagenet-only-200 \
  --epochs 200 --lr 1e-4 --lr_backbone 1e-5 --lr_drop 80 \
  --no-grasps --no-adj-loss-warmup --adj_loss_coef 1 \
  --save_checkpoint_interval 10 --seed 42
```

Use this output directory only for this new experiment. It starts at epoch 0,
trains for 200 epochs, and leaves the continuation job and its checkpoints
separate. The initial rates are the repository's training defaults, ten times
the continuation rates, to give the randomly initialized task layers larger
updates. This compares training recipes; isolating initialization alone would
require matched learning rates or equivalent learning-rate tuning for both.
The 23-hour allocation is a limit, not a measured completion estimate.

Choose saved checkpoints using validation results, especially class-2
precision/recall/F1 alongside detection quality and class-1 scores. The training
loop's `test_*` log entries are computed on the validation loader. Reserve the
test split for final comparisons. Keep the loss and augmentation settings fixed
initially; a fresh initialization does not address relationship imbalance.
If fresh training converges more slowly, use its validation trend to decide
whether to extend training. Do not interpret a single 200-epoch run as evidence
of the best possible performance for either initialization.

## Resume and monitor

To continue the verified ten-epoch local proximity run, transfer that run's
`checkpoint.pth`, the matching exported proximity dataset, and the current
source (including uncommitted changes) to Turing. Its saved state contains 10
completed epochs, 43 classes, a three-class adjacency head, learning rates
`1e-5` / `1e-6`, and StepLR drops every 80 epochs. Do not use a dataset with a
changed class registry for this resume.

From the repository root on Turing, with the working CUDA/Python environment
activated, this extends it to **200 total epochs (190 additional)**:

```bash
export PYTHON_BIN="$(command -v python)"
# Set CUDA_MODULE to the version matching that environment and its extensions.
sbatch --job-name=proximity-200 --partition=short --time=0-23:00:00 \
  scripts/train_turing.sbatch \
  data/combined_datasets/combined_real_cluttered_lab_proximity \
  checkpoints/proximity-turing-200 \
  --resume checkpoints/proximity-local-20261118-223123/checkpoint.pth \
  --epochs 200 --lr 1e-5 --lr_backbone 1e-6 --lr_drop 80 \
  --no-grasps --no-adj-loss-warmup --adj_loss_coef 1 \
  --save_checkpoint_interval 10
```

This retains the optimizer and original LR schedule, including drops after 80
and 160 completed epochs. Do not pass `--finetune_ignore`,
`--pretrain_model_path`, or `--resume_reset_lr` for this continuation. It does
not restart from the paper's checkpoint or reinitialize the relationship head.
The 23-hour request is a scheduling allowance, not an estimate of measured
Turing runtime. Turing documents `short` for under 24 hours and `long` for
longer jobs; request `--partition=long --time=2-00:00:00` instead only if needed
and allowed by your allocation.

The latest `checkpoint.pth` saves every epoch. Numbered checkpoints save every
ten completed epochs plus the final epoch, avoiding roughly 150 GB of archive
files over this continuation. Around 20 full states remain (roughly 16 GB at
the local checkpoint size). In this source version, the save-interval option
is effective; the previous code ignored it and archived every epoch. Its new
default of 1 preserves that previous behavior for commands without the flag.
After timeout, repeat the command with
`--resume checkpoints/proximity-turing-200/checkpoint.pth` and the same total
epoch target. Keep the same dataset/model settings. There is no automatic
requeue; the unfinished epoch may need repeating.

Check class-2 precision/recall/F1 on the validation split at saved checkpoints;
a lower aggregate loss alone does not establish proximity learning. This run
keeps the loss/data settings unchanged to test the effect of longer training.

Resume a checkpoint from the **same architecture and class mapping**:

```bash
sbatch scripts/train_turing.sbatch \
  /absolute/path/to/exported_dataset \
  /absolute/path/to/checkpoints/turing-proximity \
  --resume /absolute/path/to/checkpoints/turing-proximity/checkpoint.pth \
  --epochs 60

squeue --me
tail -f slurm-d2tripo-train-JOBID.out
scancel JOBID
```

`--epochs` is the total target, not additional epochs. Resume restores optimizer
and scheduler state; use `--resume_reset_lr --lr ... --lr_backbone ...` only for
intentional rate changes. Checkpoints save after each training epoch; a timeout
can lose the unfinished epoch. Resubmission/resume is manual. Logs go to the
submission directory; checkpoints/config/metrics go to `OUTPUT_DIR`. Use a new
output directory for each independent experiment.

Override Slurm resources **before** the script name and training options after
the two paths:

```bash
sbatch --time=0-02:00:00 --mem=48G scripts/train_turing.sbatch \
  /absolute/path/to/exported_dataset /absolute/path/to/new-output --epochs 2
```

Keep one node, one task, and one GPU; the script uses single-process training
and preserves Slurm's GPU mapping. Check `idle_gpus` and `scluster` on Turing
before choosing hardware. Add `sbatch --account=...` if your allocation requires
it. Resource defaults are starting points, not measured Turing requirements.

Official references: [submission scripts](https://docs.turing.wpi.edu/getting-started/writing/),
[GPU modules](https://docs.turing.wpi.edu/software/cuda/),
[Python environments](https://docs.turing.wpi.edu/software/python/), and
[Slurm options and monitoring](https://docs.turing.wpi.edu/getting-started/slurm_guide/).
