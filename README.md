# SogCLR on Texas A&M Grace

The source matches the supplied assignment code with the previously prepared single-GPU full resume patch. Training hyperparameters and augmentation remain unchanged. Unlike Colab, this uses Slurm and local cluster files. Training and evaluation outputs are saved on the filesystem, including resume_latest.pth and per-epoch weights.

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
sbatch train.slurm
squeue -u "$USER"
tail -f sogclr_train_JOBID.log
```

Edit the optional account line or submit with `sbatch --account=YOUR_ACCOUNT train.slurm` if needed. The GPU job is limited to 24 hours; use the appropriate Grace time/account policies. `--gres=gpu:1` requests one available NVIDIA GPU, without choosing a model. To request a T4, use `--gres=gpu:t4:1`; GPU type affects speed, availability and numerical results.

Checkpoint is written at the end of each epoch to `output/sogclr_cc3m_g0.8_e30/resume_latest.pth`. Resubmit `sbatch train.slurm` after a timeout or interruption; it automatically resumes from that full checkpoint. The code saves model-only `checkpoint_N.pth` files for evaluation. Old model-only checkpoints cannot fully resume. The program does not restart itself after a job ends. Loss of the active epoch is possible when interrupted.

When all 30 epochs finish:

```
sbatch evaluate.slurm
```

Evaluation uses checkpoint_30.pth. Check `sogclr_eval_JOBID.log` and `output/evaluation` for metrics. Jobs access the pretrained caches above. Model and log files remain only as long as the storage filesystem's retention policy permits; copy important results to suitable long-term storage. Do not run two training jobs simultaneously against the same output directory.

The notebook also requires internet/model access and a CUDA GPU. The Grace
validation job `20742875` completed successfully on an A100 node (`g090`): all
datasets extracted and passed path checks, one real training batch saved full
state, a resumed batch restored all state exactly, and a model-only checkpoint
was rejected. See `sogclr_verify_20742875.log` for the verification record.
Production training was submitted as job `20742883`; its log is
`sogclr_train_20742883.log`. Evaluation job `20742924` is queued with
`afterok:20742883`, so it becomes eligible only after training succeeds.
Its log will be `sogclr_eval_20742924.log`.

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
ImageNet; training extracts CC3M and COCO. Resubmission validates the
dataset-relative image path so a new Slurm temporary directory is accepted.
The assignment's batch size, optimizer, scheduler, loss, augmentation and
evaluation calculations are unchanged.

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
tail -f sogclr_train_JOBID.log
```

`submit_train.sh` refuses to submit another active `sogclr_train` job from this
project. A second lock protects the training output even if someone bypasses
the helper and submits `train.slurm` directly. No automatic resubmission loop is
installed. Run the helper again after the old job has ended.

Full state is published atomically at the end of every epoch, after the scheduler
step, to `output/sogclr_cc3m_g0.8_e30/resume_latest.pth`. It includes the model,
optimizer, scheduler, AMP scaler, all plain loss tensors, next epoch and Python,
NumPy, Torch CPU and CUDA RNG state. An interruption may lose the active epoch.
With no full checkpoint, training starts from epoch one. Any existing model-only
checkpoints and their logs are moved into a dated `model_only_backup_*` folder
before a fresh run; they are never used as full training state. A malformed
`resume_latest.pth` causes an error and must be inspected.

Evaluation is already queued for the current training run. To inspect it:

```bash
squeue -j 20742883,20742924
tail -f sogclr_eval_20742924.log  # Available once evaluation starts.
```

For future runs, queue evaluation after the corresponding training job, or
submit it directly once all 30 epochs complete (check for an existing job first):

```bash
sbatch --dependency=afterok:TRAIN_JOBID evaluate.slurm
# Or, after successful completion:
sbatch evaluate.slurm
tail -f sogclr_eval_JOBID.log
cat output/evaluation/coco_log.txt
cat output/evaluation/zeroshot_imagenet_log.txt
```

Evaluation explicitly loads `output/sogclr_cc3m_g0.8_e30/checkpoint_30.pth`.
This follows the supplied assignment README and original `iSogCLR/eval.slurm`.
The best-validation-checkpoint selection code is commented out in `clip.py`;
there is no active ranking or automatic selection among epochs. ImageNet is
read from the compute node's staged dataset directory.
Check job completion with `sacct -j JOBID --format=JobID,State,ExitCode,Elapsed`.
Scratch survives job termination but is not backed up or intended as archival
storage; copy final results to long-term storage.

HPRC references: [batch jobs and temporary storage](https://hprc.tamu.edu/kb/User-Guides/Grace/Batch/),
[WebProxy](https://hprc.tamu.edu/kb/Software/WebProxy/),
[file transfers](https://hprc.tamu.edu/kb/Helpful-Pages/File-Transfer/),
[filesystem quotas and backup policy](https://hprc.tamu.edu/kb/User-Guides/Grace/Filesystems_and_Files/).
