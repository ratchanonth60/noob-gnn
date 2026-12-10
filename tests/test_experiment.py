from dataclasses import dataclass
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from agents.evaluator import Scores
from core.decoder import ThetaDecoder
from evolution.population import SearchSettings, breed, evolve
from evolution.selection import Candidate
from experiments.run import run_experiment


@dataclass
class EncodedFixture:
    latents: list
    state_dict: dict


class RoundTripFixture:
    def __init__(self):
        self.decode_count = 0

    def encode(self, model, *, batch_size):
        state = model.state_dict()
        return EncodedFixture([tensor * 2 for tensor in state.values()], state)

    def decode(self, item, *, batch_size):
        self.decode_count += 1
        weights = {key: tensor / 4 for key, tensor in zip(item.state_dict, item.latents)}
        return SimpleNamespace(state_dict=weights)


class ExperimentTest(TestCase):
    def test_search_uses_shared_parents_and_holds_out_test_examples(self):
        rng = torch.Generator().manual_seed(42)
        images = torch.randn(24, 3, 32, 32, generator=rng)
        labels = torch.arange(24) % 10
        train = TensorDataset(images[:12], labels[:12])
        validation = TensorDataset(images[12:18], labels[12:18])
        test_reads = []

        class TestDataset(TensorDataset):
            def __getitem__(self, index):
                test_reads.append(index)
                return super().__getitem__(index)

        codec = RoundTripFixture()

        def assert_held_out(*args, **kwargs):
            self.assertEqual(test_reads, [])
            return evolve(*args, **kwargs)

        with patch("experiments.run.evolve", side_effect=assert_held_out):
            report, winners = run_experiment(
                codec, (train, validation, TestDataset(images[18:], labels[18:])), "cpu", 5, 1, 1, 8,
                SearchSettings(generations=2, children=3),
            )

        self.assertEqual(codec.decode_count, 8)
        self.assertEqual(set(winners), {"reconstructed", "latent", "weights"})
        self.assertAlmostEqual(report["parents"][0]["relative_weight_l2"], 0.5)
        self.assertTrue(test_reads)
        for name in ("latent", "weights"):
            arm = report[name]
            self.assertEqual(arm["candidate_evaluations_in_budget"], 6)
            history = [row["validation_loss"] for row in arm["history"]]
            self.assertEqual(history, sorted(history, reverse=True))
            starting_loss = min(p["reconstructed_validation"]["loss"] for p in report["parents"])
            self.assertEqual(history[0], starting_loss)
            self.assertIn("accuracy", arm["test"])

    def test_crossover_weights_and_zero_mutation(self):
        result = breed(
            (torch.tensor([4.0, 8.0]),), (torch.tensor([0.0, 4.0]),),
            SearchSettings(alpha=0.25, mutation_rate=0), torch.Generator().manual_seed(1),
        )
        torch.testing.assert_close(result[0], torch.tensor([1.0, 5.0]))

    def test_hybrid_runs_all_four_arms_from_the_same_reconstruction(self):
        rng = torch.Generator().manual_seed(6)
        images = torch.randn(12, 3, 32, 32, generator=rng)
        labels = torch.arange(12) % 10
        datasets = tuple(TensorDataset(images[i:i + 4], labels[i:i + 4]) for i in (0, 4, 8))
        settings = SearchSettings(generations=1, children=2, hybrid_steps=1)

        # The fixture's decode is differentiable and uses the same weights in scoring.
        with patch.object(ThetaDecoder, "differentiable", ThetaDecoder.decode):
            report, winners = run_experiment(
                RoundTripFixture(), datasets, "cpu", 7, 1, 1, 4, settings,
            )
        self.assertEqual(set(winners), {"reconstructed", "latent", "weights", "hybrid", "adamw"})
        starting_loss = min(p["reconstructed_validation"]["loss"] for p in report["parents"])
        for arm in ("latent", "weights", "hybrid", "adamw"):
            self.assertEqual(report[arm]["history"][0]["validation_loss"], starting_loss)
            self.assertEqual(report[arm]["candidate_evaluations_in_budget"], 2)
            self.assertEqual(report[arm]["optimizer_steps"], 2 if arm in ("hybrid", "adamw") else 0)
            self.assertIn("accuracy", report[arm]["test"])

    def test_candidate_finishing_after_deadline_cannot_win(self):
        elapsed = 0.0
        weight = torch.tensor([1.0])
        parent = Candidate((weight,), {"weight": weight}, Scores(2.0, 0.5))

        def score(_weights):
            nonlocal elapsed
            elapsed += 2.0
            return Scores(1.0, 0.9)

        with patch("evolution.population.perf_counter", side_effect=lambda: elapsed):
            winner, stats = evolve(
                [parent, parent], lambda genome: {"weight": genome[0]}, score,
                SearchSettings(seconds=1, children=1), seed=1,
            )

        self.assertIs(winner, parent)
        self.assertEqual(stats["candidate_evaluations_started"], 1)
        self.assertEqual(stats["candidate_evaluations_in_budget"], 0)
        self.assertEqual(stats["search_wall_seconds"], 2.0)
