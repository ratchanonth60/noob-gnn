# ThetaForge project memory

## Objective

Measure reconstruction fidelity on a small CNN. Then test whether latent evolution finds better CNNs under the same measured wall-clock budget as evolution in weight space.

## Decisions

- Use Theta-200M and the SmallCNN parameter names and shapes from the official CIFAR-10 demo so the checkpoint can resolve conditioning by architecture. Recheck LAPE coverage when changing the architecture. [Upstream training notebook](https://github.com/weightspacelabs/theta/blob/7953fb4206bb00522661e397c56a4da22c9bd74d/notebooks/train.ipynb)
- Fork both parents from one trained CNN and continue them with distinct shuffle seeds to keep corresponding filters aligned. Both search arms start from the same reconstructed networks. Retain untouched parent results for comparison.
- Rank by validation cross-entropy. Report test accuracy and loss after selection. Fixed generations match evaluation counts. A wall-clock limit includes proposals, optimizer steps, decoding and validation. The report also includes shared training and reconstruction time.
- Hybrid evolves latents and polishes children with AdamW on training batches through the frozen Theta decoder. The weight AdamW control continues both reconstructed parents and alternates validation snapshots. Both gradient arms use the same minibatch sequence for a seed.
- Use the original project layout. `train.py` is the main entry point, `experiments/run.py` coordinates the benchmark, `agents/` contains runtime architecture and evaluation code, and `dashboard/index.html` reads run reports. Keep the `thetaforge` command and package imports compatible.
- Use seed 2001 for the CIFAR-10 pilot with train and validation data. Check both crossover endpoints with the search decoder, measure relative weight L2 for eight mutation-only children in each space, and check one latent AdamW step. Use fresh seeds 2002–2006 for the held-out comparison with 120 seconds per arm and two Hybrid steps per child. Follow the [paired run commands](README.md#paired-cifar-10-benchmark).

## Verified state

- The upstream repository documents the pipeline API and public checkpoint. Its training notebook describes the CNN used here.
- All seven tests in `python -m unittest discover -s tests` passed with PyTorch 2.5.1 from local wheels. Fixture coverage includes the four-arm comparison, gradients, the common start, held-out test access and rejection of over-budget candidates.
- An offline smoke check used the upstream Theta tokenizer and windowing source with a small PyTorch decoder fixture. The inference and gradient paths produced matching weights across multiple windows, and gradients reached the latent while the decoder stayed frozen. The dashboard's report import, error state and sliders also passed a JavaScript smoke check.
- The 2026-12-11 review reran all seven offline tests. A simulated one-second budget with a two-second decode reported one `candidate_evaluations_started`, zero validation calls and zero candidates in budget. The winner correctly stayed the parent. Interpret the first counter as proposals started. The runner records one combined round-trip time for both parents and omits validation of the reconstructed parents from its shared timing fields.
- After implementing the pilot, all 12 tests passed with PyTorch 2.5.1 from the cached wheels. The deadline regression reports one proposal started, zero validations started and zero validations finished in budget when decode overruns. New reports include per-parent round-trip time and shared reconstructed-parent validation time. Temporary CLI smoke tests used synthetic splits and a decoder fixture to exercise the pilot and five timed reports with four arms through the paired summary.
- Real pilot attempt: `python train.py --benchmark cifar10 --pilot --seed 2001 --search-seconds 120 --hybrid-steps 2 --output-dir runs/pilot-2001` using the cached PyTorch environment. It exited on missing `safetensors` before checkpoint loading. The shell could not resolve PyPI, Hugging Face or the CIFAR-10 host, and the approval policy rejected the download retry outside the sandbox. No checkpoint revision or real run report was obtained.
- Versioned Codex role definitions are under `.agents/`. The managed workspace rejected writes to `.codex/`.

## Next experiment

Run the documented CIFAR-10 pilot with a pinned Theta-200M revision. Inspect reconstruction on validation, crossover endpoint fidelity, mutation distances, the latent gradient check and completed evaluations before locking the search settings. Run the five fresh seeds and keep the paired summary with the underlying run reports. Validate the MNIST and Vision Transformer benchmark paths with their real datasets before comparing their results.
