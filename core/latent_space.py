import torch

Genome = tuple[torch.Tensor, ...]
Weights = dict[str, torch.Tensor]


def latent_genome(encoded):
    return tuple(latent.detach().cpu() for latent in encoded.latents)


def weight_genome(weights, names):
    return tuple(weights[name].detach().cpu() for name in names)
