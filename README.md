# SEM Image Restoration with Measured-Degradation Awareness and Operator-Selected Multi-Exit Inference

Code, trained weights and per-image results for the paper:

> A. Sundararaman, Deepika J, A. B A, H. S. R. R. Annapareddy,
> *SEM Image Restoration with Measured-Degradation Awareness, Operator-Selected
> Multi-Exit Inference, and Defect-Preservation Analysis.*

The task is blind joint denoising and 2x super-resolution of scanning electron
microscopy (SEM) images, from 128x128 noisy inputs to 256x256 estimates.

## What is here

```
core/src/            network, degradation model, losses, metrics, dataset, training loop
experiments/arch/    architecture variants used in the comparison and ablation studies
experiments/tools/   training, scoring, ablation, multi-exit and baseline scripts
experiments/results/ per-image results behind the tables in the paper
weights/             trained weights for the three training seeds, plus SHA1SUMS
```

## Trained weights

`weights/` holds the single-exit network (Proposed method 1) for the three
training seeds reported in the paper. The SHA-1 values quoted in the manuscript
are the first 12 characters of these:

| file | SHA-1 (first 12) | seed | selected epoch |
|---|---|---|---|
| `e1f_gate_seed0.pt` | `61587e96f554` | 0 | 89 |
| `e1f_gate_seed1.pt` | `35068b3b26d3` | 1 | 90 |
| `e1f_gate_seed2.pt` | `eed004ccf185` | 2 | 32 |

Verify with `sha1sum -c SHA1SUMS` (or `Get-FileHash -Algorithm SHA1` on Windows).

Seed 0 reproduces 23.8296 dB PSNR and 0.62104 SSIM on the 297 recorded test pairs.

## Data

The reference images come from the public **NFFA-EUROPE** SEM collection.

The **noisy observations** of the paired benchmark were provided by a third party
and are not ours to redistribute, so they are **not** in this repository. They may
be available from the corresponding author on reasonable request, subject to the
provider's permission.

Everything that does not depend on those files can be reproduced from the
NFFA-EUROPE images using the degradation generator in `core/src/degrade.py`.
The per-image outputs behind the paper's tables are in `experiments/results/`,
so the reported numbers can be checked without re-running any training.

## Requirements

```
pip install -r requirements.txt
```

`requirements.txt` is the full `pip freeze` of the environment that produced the
reported results: Python 3.13, PyTorch 2.13.0, CUDA 12.6, Windows 11, on an
NVIDIA GeForce RTX 4050 Laptop GPU. The extra index URL at the top is needed
because the CUDA 12.6 torch builds are not on PyPI; without it pip installs a
CPU build.

Seed 0 was trained on NVIDIA A100-SXM4-80GB GPUs; seeds 1 and 2 on the laptop
GPU. Exit latencies were measured on an NVIDIA H100 NVL.

## Reproducing the main results

Scoring the released weights on a prepared test folder:

```
python experiments/tools/score_multiexit.py --ckpt weights/e1f_gate_seed0.pt --test <test_data>
```

Training the three seeds with the recipe used in the paper:

```
python experiments/tools/run_seeds.py
```

Ablations and the multi-exit study:

```
python experiments/tools/run_ablation.py
python experiments/tools/train_multiexit.py
python experiments/tools/run_exitcount.py
```

The scripts default to the directory layout above and take `--data` / `--test`
to point at a data folder. They were written for a Windows machine with a local
virtual environment, so paths may need adjusting for other setups.

## Notes

Several scripts carry defaults and comments from the environment they were
developed in. They are kept as they were run, rather than tidied after the fact,
so that what is published is what produced the numbers.

## Licence

MIT, see `LICENSE`.
