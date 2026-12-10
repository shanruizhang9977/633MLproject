# SogCLR on Texas A&M Grace

The source matches the supplied assignment code with the previously prepared single-GPU full resume patch. Training hyperparameters and augmentation remain unchanged. Unlike Colab, this uses Slurm and local cluster files. Training and evaluation outputs are saved on the filesystem, including `resume_latest.pth` and the final `checkpoint_30.pth`.

## Get the code on another computer

Clone this repository with `git clone <repository-url> sogclr_hprc`, or download
its source ZIP from the repository host. A private repository requires signing
in with an account that has access.

The Git copy contains source code, the notebook, dependency lists, and job
scripts. Datasets and caption annotations, downloaded archives, model caches,
checkpoints, logs, validation outputs, and the virtual environment are excluded
by `.gitignore`. Recreate dependencies and fetch data separately using the setup
instructions below. The Grace environment and Slurm scripts target the cluster.

## Set up

Upload and extract this package into a persistent project directory (prefer $SCRATCH if adequate quota and retention). Keep the project at the same absolute path between resumed jobs, since resume validates training paths. Put the four existing archives in `archives/`:

* clip_train.tar.gz
* cc3m_subset_100k.tar.gz
* mscoco_val.tar.gz
* val.tar

Obtain the files from your Google Drive backup using your computer and scp or another approved transfer method. The package does not contain or download these datasets. Verify your available space and scratch retention policy.

Load a Grace Python 3.10 or 3.11 module (find names using `module spider Python`), then execute `bash setup_env.sh` with network access. Configure the same module load in both Slurm scripts if it is not inherited by jobs; the virtual environment depends on its Python module. Running setup installs CUDA PyTorch wheels and other dependencies. If external access is unavailable consult HPRC for an approved installation method.

Run `python prepare_data.py` to extract archives. This can be lengthy: use a suitable compute allocation if required by site policy. The extraction assumes trusted archives and requires significant free space. Repeating skips previously completed archives; remove the relevant marker in `.extracted` to force a re-extraction if needed.

Before the first GPU job, cache pretrained weights on an internet-enabled machine in this project:

```
source .venv/bin/activate
export HF_HOME="$PWD/cache/huggingface"
export TORCH_HOME="$PWD/cache/torch"
python prefetch_models.py
```

If external access is blocked on compute nodes this cache is required. Use the same environment/modules on compute nodes. Inspect prefetch failures rather than continuing with incomplete weights.

## Submit from project directory

```
sbatch train.slurm  # AdamW baseline
squeue -u "$USER"
tail -f logs/sogclr_train_JOBID.log
```

## Optimizer comparison

Every loss/optimizer pair is one isolated run under `runs/`, named simply as
`<loss>__<optimizer>` - for example, `runs/sogclr__adamw/`. Fixed settings
(30 epochs, batch size 128, seed 42, and optimizer defaults) live in
`run_manifest.json` and `args.json`, rather than cluttering the folder name.
The run directory contains full checkpoint state and an `evaluation/` directory.
All logs live under `logs/`: Slurm output uses `logs/sogclr_<mode>_JOBID.log`,
and run-specific logs mirror the output path, for example
`logs/runs/sogclr__adamw/train_log.jsonl` and
`logs/runs/sogclr__adamw/evaluation/coco_log.txt`. Setup output is appended to
`logs/setup_env.log`. Existing logs have been moved into the same layout.
The tracked `logs/.gitkeep` ensures the folder exists before Slurm opens its
output file; if removed, recreate it with `mkdir -p logs` before submitting.
For an output directory outside the project, logs use a distinct folder under
`logs/external/`; use the launcher's `--print-log-dir` option to print its
location. Evaluation resolves
and uses the same directory, so results cannot overwrite another model.

The comparison set is AdamW, Adam, and SGD with Nesterov momentum 0.9. The
configured SGD starting point is learning rate 0.03 and weight decay 0.0001;
tune the learning rate on validation data before making a final optimizer claim.

```bash
# Each command produces a separate, self-contained run directory.
bash submit_train.sh                              # AdamW
SOGCLR_OPTIMIZER=adam bash submit_train.sh        # Adam
SOGCLR_OPTIMIZER=sgd bash submit_train.sh         # SGD + Nesterov momentum
SOGCLR_LOSS=cyclip bash submit_train.sh            # CyCLIP + AdamW

# Evaluate the matching finished run, writing into that run's evaluation/ directory.
SOGCLR_OPTIMIZER=sgd sbatch evaluate.slurm
```

Use `SOGCLR_RUN_NAME=short-description` to choose a readable folder name, or
`SOGCLR_RUN_DIR=output/sogclr_cc3m_g0.8_e30` to resume the legacy baseline
directory after downloading it from Grace. For a future non-default SogCLR
gamma, `SOGCLR_GAMMA=0.6` automatically adds `__gamma0p6` to the folder name.

Edit the optional account line or submit with `sbatch --account=YOUR_ACCOUNT train.slurm` if needed. The GPU job is limited to 24 hours; use the appropriate Grace time/account policies. `--gres=gpu:1` requests one available NVIDIA GPU, without choosing a model. To request a T4, use `--gres=gpu:t4:1`; GPU type affects speed, availability and numerical results.

Training does not run validation after each epoch. It saves only the final
model-only `checkpoint_30.pth` after epoch 30, while a separate full-state
`resume_latest.pth` is still written every epoch so interrupted training can
continue exactly. The full MS-COCO retrieval and ImageNet zero-shot validation
run once afterward in the separate evaluation job. Old model-only checkpoints
cannot fully resume. The program does not restart itself after a job ends. Loss
of the active epoch is possible when interrupted.

When all 30 epochs finish:

```
sbatch evaluate.slurm
```

Evaluation loads that run's `checkpoint_30.pth` and writes final metrics to
its `evaluation/` directory. Text metric logs go to the corresponding
`logs/runs/<run-name>/evaluation/` directory, and captured job output goes to
`logs/runs/<run-name>/`. Jobs access the pretrained caches above. Model and log files remain
only as long as the storage filesystem's retention policy permits; copy
important results to suitable long-term storage. Do not run two jobs against
the same run directory.

The notebook also requires internet/model access and a CUDA GPU. The Grace
validation job `20742875` completed successfully on an A100 node (`g090`): all
datasets extracted and passed path checks, one real training batch saved full
state, a resumed batch restored all state exactly, and a model-only checkpoint
was rejected. See `logs/sogclr_verify_20742875.log` for the verification record.
Production training was submitted as job `20742883`; its log is
`logs/sogclr_train_20742883.log`. Evaluation job `20742924` is queued with
`afterok:20742883`, so it becomes eligible only after training succeeds.
Its log will be `logs/sogclr_eval_20742924.log`.

## Configuration installed on Grace (2026-11-29)

Project: `/scratch/user/shanruizhang/633project/sogclr_hprc`.
The instructions in this section supersede the generic setup and submission
examples above. Use this absolute project path for later submissions.

All four archives can be fetched directly from the source links in
`iSogCLR/README.md`; no personal Drive upload is required while those links work:

```bash
cd /scratch/user/shanruizhang/633project/sogclr_hprc
module purge
module load GCCcore/13.2.0 Python/3.11.5
python download_data.py
```

The downloader uses only the Python standard library, skips completed files,
retries failed transfers and attempts HTTP range resume for `.part` files.
It checks the published source byte sizes and rejects HTML permission pages.
Archives remain in `archives/`. For transfers exceeding an hour use a Grace
data-transfer node. If a source becomes unavailable, place your backed-up archive
at `archives/<original filename>`.

The private `.venv` uses `GCCcore/13.2.0 Python/3.11.5`, PyTorch 2.4.1+cu121,
torchvision 0.19.1+cu121 and the supplied setup dependencies. Both GPU scripts
source `grace_env.sh` explicitly. To recreate the environment, load the modules
above and run `bash setup_env.sh`. Installed versions are recorded in
`requirements_grace.lock.txt` after successful setup.

Slurm scripts charge account `132702698255` and request one A100, eight CPUs,
48 GB RAM, and 24 hours for training (four hours for evaluation). The short
`verify.slurm` allocation downloads pretrained weights with HPRC's `WebProxy`
module, extracts and validates the datasets, and exercises the actual training
code on one real 128-example batch per test epoch. Its output is isolated under
`validation/resume_check_JOBID/`. It verifies optimizer, scheduler, AMP scaler,
SogCLR running tensors and all RNG states on resume, and rejects a model-only
checkpoint. Production jobs use the persistent model cache in offline mode.

Your shared scratch file-count quota cannot accommodate all extracted images
plus your existing files. `run_job.sh` therefore extracts the required images to
the compute node's `$TMPDIR`, validates every annotated training/COCO image path,
and cleans up its local directory on exit. Archives, captions, model caches,
checkpoints and logs remain in this project. Evaluation extracts COCO and
ImageNet; training extracts CC3M and COCO, while the separate evaluation job
extracts COCO and ImageNet. Resubmission validates the dataset-relative image
path so a new Slurm temporary directory is accepted.
The assignment's batch size, scheduler, augmentation and evaluation
calculations are unchanged; the selected loss and optimizer are recorded in
each run manifest.

The completed 30-epoch run used **500 warmup steps** in the first epoch, with
the learning rate increasing from `1e-5` to `2e-4` at the existing 100-batch
scheduler cadence, followed by cosine decay. `run_experiment.py` now passes
`--warmup_steps 500` explicitly. This clarifies the setting and preserves the
original learning-rate schedule; the completed run does not need retraining.
Historical configs record this as `warmup_epochs=5`, which meant five
100-batch intervals rather than five full epochs. The legacy option and
internal scheduler units remain compatible with existing resume checkpoints.
The existing checkpoints, saved configs and evaluation results are unchanged.

Submit or resume training with the duplicate-checking helper:

```bash
bash submit_train.sh
squeue -u "$USER"
tail -f logs/sogclr_train_JOBID.log
```

`submit_train.sh` refuses to submit another active job for the same run
directory. A second lock protects that run even if someone bypasses the helper
and submits `train.slurm` directly. Different run directories are isolated.
No automatic resubmission loop is installed. Run the helper again after the
same run's old job has ended.

Full state is published atomically at the end of every epoch, after the scheduler
step, to the current run directory's `resume_latest.pth`. It includes the
model, optimizer, scheduler, AMP scaler, all plain loss tensors, next epoch and
Python, NumPy, Torch CPU and CUDA RNG state. An interruption may lose the active
epoch. With no full checkpoint, training starts from epoch one. Any existing
model-only checkpoints and their logs are moved into a dated
`model_only_backup_*` folder before a fresh run, with logs in the matching
folder under `logs/`; they are never used as full
training state. A malformed `resume_latest.pth` causes an error and must be
inspected.

Evaluation is already queued for the current training run. To inspect it:

```bash
squeue -j 20742883,20742924
tail -f logs/sogclr_eval_20742924.log  # Available once evaluation starts.
```

For future runs, queue evaluation after the corresponding training job, or
submit it directly once all 30 epochs complete (check for an existing job first):

```bash
SOGCLR_OPTIMIZER=sgd sbatch --dependency=afterok:TRAIN_JOBID evaluate.slurm
# Or, after successful completion:
SOGCLR_OPTIMIZER=sgd sbatch evaluate.slurm
tail -f logs/runs/sogclr__sgd/slurm_evaluate_JOBID.log
cat logs/runs/sogclr__sgd/evaluation/coco_log.txt
cat logs/runs/sogclr__sgd/evaluation/zeroshot_imagenet_log.txt
```

Evaluation explicitly loads the selected run directory's `checkpoint_30.pth`.
It runs the supplied MS-COCO retrieval and ImageNet zero-shot validation once
after training. ImageNet is read from the compute node's staged dataset
directory.
Check job completion with `sacct -j JOBID --format=JobID,State,ExitCode,Elapsed`.
Scratch survives job termination but is not backed up or intended as archival
storage; copy final results to long-term storage.

## Corrected global contrastive loss state

SogCLR and `isogclr_new` now store their exponential moving averages in log
space and compute normalization in FP32 outside encoder autocast. This removes
the fixed epsilon on a rescaled denominator. New full checkpoints use
`criterion_state_version=2`; a legacy full-state checkpoint is rejected for
corrected training. Existing model-only checkpoints remain usable for inference
and evaluation. Keep completed historical runs and use a new run name for
training with the corrected implementation.

`isogclr_new` now honors `eta_init` and `beta_u` for its per-sample temperature
updates. The launcher defaults remain `0.03` and `0.9`; explicit overrides are
available as `--eta-init` / `--beta-u`, or `SOGCLR_ETA_INIT` / `SOGCLR_BETA_U` in
the submission scripts. Historical runs actually used hard-coded `1e-5` and
`0.5`. The larger configured step may drive temperatures to their existing
bounds, so inspect temperature dynamics before committing to new full runs.
Effective settings are written to `effective_loss_config.json` and the full
checkpoint. The per-sample temperature tensors and their momentum state are
saved and restored with the log averages.

`verify.slurm` now runs numerical regressions and real training/save/resume
checks for both SogCLR and iSogCLR, including rejection of model-only resume.

Gamma schedules are supported for both `sogclr` and `isogclr_new`. The cosine
schedule moves from `SOGCLR_GAMMA` to `SOGCLR_GAMMA_FINAL` over 30 epochs,
including both endpoints. It changes the moving-average coefficient only;
iSogCLR's individualized temperature updates retain their configured settings.
Keep gamma variants separate from the completed `__logv2` baseline using
`SOGCLR_RUN_NAME=isogclr_new__sgd__logv2`; non-default gamma or cosine settings
automatically append their gamma values and schedule to the folder name.
Use the same environment settings for training and its dependent evaluation.

HPRC references: [batch jobs and temporary storage](https://hprc.tamu.edu/kb/User-Guides/Grace/Batch/),
[WebProxy](https://hprc.tamu.edu/kb/Software/WebProxy/),
[file transfers](https://hprc.tamu.edu/kb/Helpful-Pages/File-Transfer/),
[filesystem quotas and backup policy](https://hprc.tamu.edu/kb/User-Guides/Grace/Filesystems_and_Files/).
