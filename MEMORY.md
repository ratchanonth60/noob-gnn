# ThetaForge project memory

## Objective

Measure reconstruction fidelity on a small CNN. Then test whether latent evolution finds better CNNs under the same measured wall-clock budget as evolution in weight space.

## Decisions

- Use Theta-200M and the SmallCNN parameter names and shapes from the official CIFAR-10 demo so the checkpoint can resolve conditioning by architecture. Recheck LAPE coverage when changing the architecture. [Upstream training notebook](https://github.com/weightspacelabs/theta/blob/7953fb4206bb00522661e397c56a4da22c9bd74d/notebooks/train.ipynb)
- Fork both parents from one trained CNN and continue them with distinct shuffle seeds to keep corresponding filters aligned. Both search arms start from the same reconstructed networks. Retain untouched parent results for comparison.
- Rank by validation cross-entropy. Report test accuracy and loss after selection. Fixed generations match evaluation counts. A wall-clock limit includes proposals, optimizer steps, decoding and validation. The report also includes shared training and reconstruction time.
- Hybrid evolves latents and polishes children with AdamW on training batches through the frozen Theta decoder. The weight AdamW control continues both reconstructed parents and alternates validation snapshots. Both gradient arms use the same minibatch sequence for a seed.
- Use the original project layout. `train.py` is the main entry point, `experiments/run.py` coordinates the benchmark, `agents/` contains runtime architecture and evaluation code, and `dashboard/index.html` reads run reports. Keep the `thetaforge` command and package imports compatible.

## Verified state

- The upstream repository documents the pipeline API and public checkpoint. Its training notebook describes the CNN used here.
- All seven tests in `python -m unittest discover -s tests` passed with PyTorch 2.5.1 from local wheels. Fixture coverage includes the four-arm comparison, gradients, the common start, held-out test access and rejection of over-budget candidates.
- An offline smoke check used the upstream Theta tokenizer and windowing source with a small PyTorch decoder fixture. The inference and gradient paths produced matching weights across multiple windows, and gradients reached the latent while the decoder stayed frozen. The dashboard's report import, error state and sliders also passed a JavaScript smoke check.
- The real benchmark is pending. System Python is 3.9 and this workspace could not reach PyPI or Hugging Face from the shell to install the Theta dependencies and retrieve the checkpoint.
- Versioned Codex role definitions are under `.agents/`. The managed workspace rejected writes to `.codex/`.

## Next experiment

Run reconstruction with the real checkpoint and CIFAR-10. Record the checkpoint revision, test accuracy, cross-entropy, relative weight error and round-trip time for each parent. Then run the four arms with `--search-seconds` and `--hybrid-steps` across multiple seeds, and record the paired results before drawing a conclusion. Validate the MNIST and Vision Transformer benchmark paths with their real datasets before comparing their results.
