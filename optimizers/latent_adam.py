import torch
from torch.func import functional_call
from torch.nn import functional as F


def adamw_step(forward, optimizer, batch, device):
    images, labels = batch
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(forward(images.to(device)), labels.to(device))
    loss.backward()
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def latent_refiner(model, decode, batches, settings):
    device = next(model.parameters()).device

    def refine(genome, budget):
        latents = tuple(part.detach().to(device).clone().requires_grad_() for part in genome)
        optimizer = torch.optim.AdamW(latents, lr=settings.latent_lr)

        def forward(images):
            weights = {key: value.to(device) for key, value in decode(latents).items()}
            return functional_call(model, weights, (images,), strict=True)

        for _ in range(settings.hybrid_steps):
            if not budget.has_time():
                return None
            adamw_step(forward, optimizer, next(batches), device)
            budget.optimizer_steps += 1
        return tuple(latent.detach().cpu() for latent in latents)

    return refine
