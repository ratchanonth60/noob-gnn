from __future__ import annotations

import math
from dataclasses import asdict
from time import perf_counter

from torch.utils.data import DataLoader

from agents.architect import train_parents
from agents.evaluator import evaluate
from benchmarks.cifar10 import build_model
from core.decoder import ThetaDecoder
from core.encoder import encode_model
from core.latent_space import latent_genome, weight_genome
from evolution.population import evolve
from evolution.selection import Candidate, rank_by_fitness
from optimizers.hybrid_optimizer import adamw_search, hybrid_search, training_batches


def run_experiment(
    pipeline, datasets, device, seed, epochs, parent_epochs, batch_size, search, *, make_model=build_model,
):
    train, validation, test = datasets
    validation_loader = DataLoader(validation, batch_size=batch_size)
    test_loader = DataLoader(test, batch_size=batch_size)
    started = perf_counter()
    parents = train_parents(make_model, train, device, seed, epochs, parent_epochs, batch_size)
    evaluator = make_model().to(device)

    def score(weights, loader=validation_loader):
        evaluator.load_state_dict(weights)
        return evaluate(evaluator, loader)

    originals = [
        {name: value.detach().cpu() for name, value in parent.state_dict().items()}
        for parent in parents
    ]
    original_scores = [score(weights) for weights in originals]
    training_seconds = perf_counter() - started

    started = perf_counter()
    encoded = [encode_model(pipeline, parent) for parent in parents]
    genomes = [latent_genome(parent) for parent in encoded]
    decoders = [ThetaDecoder(pipeline, parent) for parent in encoded]
    reconstructed = [decoder.decode(genome) for decoder, genome in zip(decoders, genomes)]
    roundtrip_seconds = perf_counter() - started
    latent_parents = [
        Candidate(genome, weights, score(weights))
        for genome, weights in zip(genomes, reconstructed)
    ]
    if any(not math.isfinite(item.loss) for item in original_scores) or any(
        not math.isfinite(parent.validation.loss) for parent in latent_parents
    ):
        raise ValueError("Parent validation loss is non-finite")

    best_latent_parent = rank_by_fitness(latent_parents)[0]
    report = {
        "dataset_sizes": dict(train=len(train), validation=len(validation), test=len(test)),
        "training_and_parent_validation_wall_seconds": training_seconds,
        "theta_roundtrip_wall_seconds": roundtrip_seconds,
        "best_original_parent_index": min(range(len(parents)), key=lambda i: original_scores[i].loss),
        "parents": [],
    }
    winners = {"reconstructed": best_latent_parent.weights}
    if search.generations or search.seconds is not None:
        decoder = decoders[0]
        weight_names = tuple(reconstructed[0])

        def decode_weights(genome):
            return dict(zip(weight_names, genome))

        raw_parents = [
            Candidate(
                weight_genome(parent.weights, weight_names),
                parent.weights,
                parent.validation,
            )
            for parent in latent_parents
        ]
        for name, population, decode in (
            ("latent", latent_parents, decoder.decode),
            ("weights", raw_parents, decode_weights),
        ):
            winner, stats = evolve(population, decode, score, search, seed)
            report[name] = {**stats, "validation": asdict(winner.validation)}
            winners[name] = winner.weights

        if search.hybrid_steps:
            winner, stats = hybrid_search(
                latent_parents, decoder, evaluator,
                training_batches(train, batch_size, seed),
                score, search, seed,
            )
            report["hybrid"] = {**stats, "validation": asdict(winner.validation)}
            winners["hybrid"] = winner.weights

            winner, stats = adamw_search(
                raw_parents, evaluator, training_batches(train, batch_size, seed), score, search
            )
            report["adamw"] = {**stats, "validation": asdict(winner.validation)}
            winners["adamw"] = winner.weights

    # Every search and selection decision is finished before reading test examples.
    for i, (original, parent) in enumerate(zip(originals, latent_parents)):
        original_test = score(original, test_loader)
        reconstructed_test = score(parent.weights, test_loader)
        error_squared = sum(
            (value - parent.weights[key]).square().sum().item() for key, value in original.items()
        )
        norm_squared = sum(value.square().sum().item() for value in original.values())
        report["parents"].append({
            "original_validation": asdict(original_scores[i]),
            "original_test": asdict(original_test),
            "reconstructed_validation": asdict(parent.validation),
            "reconstructed_test": asdict(reconstructed_test),
            "test_accuracy_delta_pp": 100 * (reconstructed_test.accuracy - original_test.accuracy),
            "relative_weight_l2": math.sqrt(error_squared / norm_squared),
        })

    report["best_reconstructed_parent_index"] = next(
        index for index, parent in enumerate(latent_parents) if parent is best_latent_parent
    )
    for name, weights in winners.items():
        if name != "reconstructed":
            report[name]["test"] = asdict(score(weights, test_loader))
    return report, winners
