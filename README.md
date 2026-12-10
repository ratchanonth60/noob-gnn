# ThetaForge

**A research framework for testing neural network evolution with Theta-200M.**

How much accuracy does a trained network retain after encoding and decoding its weights? Can evolution in Theta's latent space find a better network than evolution in weight space from the same starting point and within the same time budget? ThetaForge tests both questions, starting with a small CNN on CIFAR-10.

[Quickstart](#quickstart) · [Paired CIFAR-10 benchmark](#paired-cifar-10-benchmark) · [Reports and checkpoints](#reports-and-checkpoints) · [Extend ThetaForge](#extend-thetaforge)

> **Research status.** Offline tests cover the benchmark workflow with a decoder fixture. The real Theta-200M benchmark is pending. [Experiment log](MEMORY.md)

## Quickstart

Use Python 3.10 or later. The first run needs access to the benchmark dataset and the Theta-200M checkpoint. The CLI uses CUDA when available and falls back to CPU. Set `--device cpu` to choose CPU explicitly.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Start with CIFAR-10 reconstruction. This trains two parent models, measures each before and after a Theta round trip, and saves the reconstructed parent with the lowest validation loss.

```bash
python train.py --output-dir runs/reconstruction-2001
```

For a short evolution run, give both search methods the same number of candidate evaluations. Each run needs a fresh output directory.

```bash
thetaforge --generations 3 --children 4 --output-dir runs/evolution-2001
```

Use `python train.py --help` for the full CLI. With a locally saved pipeline, use `--theta-path /path/to/pipeline` in place of `--theta-revision`. Set `--data-dir` to the dataset cache root if you already have the data.

| Benchmark | Model | Train / validation / test |
| --- | --- | --- |
| `cifar10` (default) | SmallCNN | 45,000 / 5,000 / 10,000 |
| `mnist` | SmallCNN with padded, three-channel inputs | 55,000 / 5,000 / 10,000 |
| `transformer` | Two-block Vision Transformer on CIFAR-10 | 45,000 / 5,000 / 10,000 |

## Experiment design

The runner trains one base model with Adam and forks it into two parents, then continues training each with a different minibatch order. A common origin helps align corresponding filters for crossover. SmallCNN follows the parameter layout in the upstream Theta CIFAR-10 demo. [Theta training notebook](https://github.com/weightspacelabs/theta/blob/7953fb4206bb00522661e397c56a4da22c9bd74d/notebooks/train.ipynb) · [Theta ViT quickstart](https://github.com/weightspacelabs/theta/blob/7953fb4206bb00522661e397c56a4da22c9bd74d/notebooks/quickstart.ipynb)

```mermaid
flowchart LR
    A["Train two parents"] --> B["Encode and reconstruct"]
    B --> C["Search from the same reconstructed parents"]
    C --> D["Select by validation loss"]
    D --> E["Score winners on the held-out test set"]
```

| Search arm | How it generates candidates |
| --- | --- |
| **Latent Evolution** | Interpolate and mutate the parents' latent tensors, then decode the child. |
| **Weight Evolution** | Apply the same crossover and mutation rules directly to the reconstructed weights. |
| **Hybrid** | Evolve latents and refine each child with AdamW on training batches through the frozen Theta decoder. |
| **Weight AdamW** | Continue training both reconstructed parents on the same minibatch sequence as Hybrid and alternate validation snapshots. |

Evolution keeps the two candidates with the lowest validation cross-entropy. Use `--alpha` to control the fitter parent's contribution. Mutation applies Gaussian noise at coordinates sampled with `--mutation-rate`. Its standard deviation is `--mutation-scale` times the tensor's RMS. Use `--latent-lr` and `--weights-lr` for the gradient arms.

`--search-seconds` assigns a wall-clock budget to each arm. Proposal generation, optimizer steps, decoding, and validation consume that budget. A candidate can win only if its validation finishes by the deadline. Shared parent training, reconstruction, and final test evaluation occur outside the search budget.

## Paired CIFAR-10 benchmark

### 1. Run a pilot

Resolve Theta-200M to a commit and keep that revision for the entire experiment. [Theta-200M checkpoint](https://huggingface.co/weightspacelabs/theta-200M)

```bash
THETA_REVISION=$(python -c 'from huggingface_hub import model_info; print(model_info("weightspacelabs/theta-200M").sha)')

python train.py --benchmark cifar10 --pilot --seed 2001 \
  --theta-revision "${THETA_REVISION:?Set the Theta-200M revision}" \
  --search-seconds 120 --hybrid-steps 2 \
  --output-dir runs/pilot-2001
```

Inspect `runs/pilot-2001/report.json` for parent reconstruction, search timing, and the `diagnostics` section. The pilot uses only the training and validation splits. It checks three things.

- With mutation disabled, `alpha=1` and `alpha=0` recover the corresponding reconstructed parents within the report's numerical tolerances.
- From the fitter parent, eight mutation-only samples per space show how far each child's weights move in relative L2 distance.
- One AdamW step through the decoder gives finite latent gradients with at least one nonzero value and changes the latent.

### 2. Confirm across five seeds

Freeze the search settings after the pilot and keep `THETA_REVISION` set to the same commit. This run uses seeds 2002–2006 on one machine. It allocates 120 seconds per arm, or 40 minutes of search across all runs, plus parent training, reconstruction, and evaluation.

```bash
(
  set -e
  for seed in 2002 2003 2004 2005 2006; do
    python train.py --benchmark cifar10 --seed "$seed" \
      --theta-revision "${THETA_REVISION:?Set the Theta-200M revision}" \
      --search-seconds 120 --hybrid-steps 2 \
      --output-dir "runs/paired-$seed"
  done

  python -m experiments.compare runs/paired-200[2-6]/report.json \
    > runs/paired-summary.json
)
```

The summary shows **Latent Evolution minus Weight Evolution** and **Hybrid minus Weight AdamW** for each seed, with mean paired differences and the number of evaluations completed within budget. Positive accuracy differences favor the first method and are expressed in percentage points. Negative loss differences favor the first method.

## Reports and checkpoints

| Output | What it contains |
| --- | --- |
| `report.json` | Parent scores before and after reconstruction, relative weight error, search history, timings, seed, checkpoint revision when available, hardware, and package versions. |
| `reconstructed.safetensors` | Weights of the reconstructed parent selected by validation loss. |
| `latent.safetensors`, `weights.safetensors`, `hybrid.safetensors`, `adamw.safetensors` | Weights of the winner from each enabled search arm. |

Accuracy in a run report ranges from 0 to 1. `test_accuracy_delta_pp` is the reconstructed parent's test accuracy minus its original test accuracy in percentage points. Timing fields include each parent's encode/decode time and a separate duration for validation of the reconstructed parents.

| Search counter | What it counts |
| --- | --- |
| `candidate_proposals_started` | Candidate construction attempts, including attempts that ran out of time before validation. |
| `candidate_evaluations_started` | Validation calls that actually started. In older reports without `candidate_proposals_started`, this field counted proposals. |
| `candidate_evaluations_in_budget` | Validation calls that finished by the deadline. |

Open the dashboard locally in a browser to inspect a report that contains test results. Its crossover controls illustrate interpolation and mutation on synthetic latents. [Dashboard](dashboard/index.html)

To reuse a saved winner, rebuild the architecture named in its report and load the state dict.

```python
import json
from pathlib import Path

from safetensors.torch import load_file

from benchmarks import load_benchmark

run = Path("runs/reconstruction-2001")
report = json.loads((run / "report.json").read_text(encoding="utf-8"))
model = load_benchmark(report["config"]["benchmark"]).build_model()
model.load_state_dict(load_file(str(run / "reconstructed.safetensors")))
model.eval()
```

## Extend ThetaForge

| If you want to change… | Start here |
| --- | --- |
| Model architecture or dataset | [`benchmarks/`](benchmarks/) defines model builders and dataset splits. |
| Theta encoding or decoding | [`core/`](core/) adapts the upstream pipeline and maps between genomes and weights. |
| Mutation, crossover, or selection | [`evolution/`](evolution/) owns candidate generation, ranking, and search budgets. |
| Gradient refinement or controls | [`optimizers/`](optimizers/) implements Hybrid and Weight AdamW. |
| Training, evaluation, or reporting | [`agents/`](agents/), [`experiments/`](experiments/), and [`train.py`](train.py) connect the benchmark to the CLI and reports. |

To add a benchmark, implement `build_model()` and `load_datasets(root, *, include_test=True)` in a module under `benchmarks/`, then register its name in [`benchmarks/__init__.py`](benchmarks/__init__.py). Return train, validation, and test datasets in that order, with `None` in the test slot during the pilot. Check checkpoint conditioning coverage (LAPE) for the new architecture's parameter names and shapes, then measure round-trip quality before running search.

Run the offline test suite after changing search or benchmarks. Use a real checkpoint and dataset for claims about model quality, and record the command, seed, revision, and budget with the resulting report.

```bash
python -m unittest discover -s tests
```

Project conventions and current experiment status live in [AGENTS.md](AGENTS.md) and [MEMORY.md](MEMORY.md).
