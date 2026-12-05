import sys
import threading
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "shared"))
sys.path.insert(0, str(ROOT))

import config
from fl_server import FLServer


def make_server() -> FLServer:
    server = object.__new__(FLServer)
    server.min_clients = 2
    server.fl_round = 1
    server.active_clients = {}
    server._active_round_id = None
    server._round_clients = set()
    server._update_weights = {}
    server._update_meta = {}
    server._round_start_ts = None
    return server


class FLServerChurnTests(unittest.TestCase):
    def test_global_evaluation_returns_loss_and_accuracy(self) -> None:
        server = make_server()
        server.device = torch.device("cpu")
        labels = torch.tensor([0, 1])
        server._test_loader = DataLoader(
            TensorDataset(torch.zeros(2, 3, 32, 32), labels),
            batch_size=2,
        )

        class FixedModel(torch.nn.Module):
            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                self.inference_mode = torch.is_inference_mode_enabled()
                return torch.tensor(
                    [[2.0, 0.0]], device=inputs.device
                ).expand(inputs.shape[0], -1)

        model = FixedModel()
        global_loss, global_accuracy = server._evaluate_global_model(model)
        expected_loss = torch.nn.functional.cross_entropy(
            torch.tensor([[2.0, 0.0], [2.0, 0.0]]), labels
        ).item()

        self.assertAlmostEqual(global_loss, expected_loss)
        self.assertEqual(global_accuracy, 0.5)
        self.assertTrue(model.inference_mode)

    def test_busy_evaluation_does_not_queue_another_model_snapshot(self) -> None:
        server = make_server()
        server.global_model = torch.nn.Linear(1, 1)
        server._evaluation_lock = threading.Lock()
        server._evaluation_future = Future()
        server._evaluation_round = 3
        server._last_evaluated_round = 0
        server._evaluation_executor = Mock()

        with patch.object(config, "EVAL_EVERY_N_ROUNDS", 1):
            scheduled = server._schedule_global_evaluation(4)

        self.assertFalse(scheduled)
        server._evaluation_executor.submit.assert_not_called()

    def test_test_loader_preloads_transformed_tensors_in_ram(self) -> None:
        class TinyTestDataset:
            def __init__(self) -> None:
                self.reads = 0

            def __len__(self) -> int:
                return 2

            def __getitem__(self, index: int) -> tuple[Image.Image, int]:
                self.reads += 1
                return Image.new("RGB", (32, 32), (255, 0, 0)), index

        source = TinyTestDataset()
        server = object.__new__(FLServer)

        with patch("fl_server.datasets.GTSRB", return_value=source):
            loader = server._load_test_loader()

        images, labels = loader.dataset.tensors
        self.assertEqual(tuple(images.shape), (2, 3, 32, 32))
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertTrue(torch.all(images[:, 0] == 1.0))
        self.assertTrue(torch.all(images[:, 1:] == -1.0))
        list(loader)
        self.assertEqual(source.reads, 2)

    def test_forced_final_evaluation_ignores_round_cadence(self) -> None:
        server = make_server()
        server.global_model = torch.nn.Linear(1, 1)
        server._evaluation_lock = threading.Lock()
        server._evaluation_future = None
        server._evaluation_round = None
        server._last_evaluated_round = 0
        server._evaluation_executor = Mock()
        server._evaluation_executor.submit.return_value = Future()

        with patch.object(config, "EVAL_EVERY_N_ROUNDS", 3):
            scheduled = server._schedule_global_evaluation(2, force=True)

        self.assertTrue(scheduled)
        server._evaluation_executor.submit.assert_called_once()

    def test_round_outside_evaluation_cadence_is_not_submitted(self) -> None:
        server = make_server()
        server.global_model = torch.nn.Linear(1, 1)
        server._evaluation_lock = threading.Lock()
        server._evaluation_future = None
        server._evaluation_round = None
        server._last_evaluated_round = 0
        server._evaluation_executor = Mock()

        with patch.object(config, "EVAL_EVERY_N_ROUNDS", 3):
            scheduled = server._schedule_global_evaluation(2)

        self.assertFalse(scheduled)
        server._evaluation_executor.submit.assert_not_called()

    def test_join_rejects_insufficient_samples(self) -> None:
        server = make_server()
        server.min_clients = 10
        server._start_round = Mock()

        server._handle_join({
            "client_id": "vehicle_1",
            "samples_count": config.MIN_LOCAL_SAMPLES - 1,
        })

        self.assertNotIn("vehicle_1", server.active_clients)
        server._start_round.assert_not_called()

        server._handle_join({
            "client_id": "vehicle_1",
            "samples_count": config.MIN_LOCAL_SAMPLES,
        })

        self.assertIn("vehicle_1", server.active_clients)

    def test_lwt_removes_departed_vehicle_before_aggregation(self) -> None:
        server = make_server()
        server.active_clients = {
            "vehicle_1": {"samples_count": 10},
            "vehicle_2": {"samples_count": 20},
            "vehicle_3": {"samples_count": 30},
        }
        server._active_round_id = "round-1"
        server._round_clients = {"vehicle_1", "vehicle_2", "vehicle_3"}
        server._update_weights = {
            "vehicle_1": b"weights-1",
            "vehicle_2": b"weights-2",
        }
        server._update_meta = {
            "vehicle_1": {"num_samples": 10},
            "vehicle_2": {"num_samples": 20},
        }
        server._aggregate = Mock()

        server._handle_leave({
            "client_id": "vehicle_3",
            "reason": "unexpected_disconnect",
        })

        self.assertNotIn("vehicle_3", server.active_clients)
        self.assertEqual(server._round_clients, {"vehicle_1", "vehicle_2"})
        server._aggregate.assert_called_once_with({"vehicle_1", "vehicle_2"})

    def test_round_is_cancelled_when_departure_leaves_too_few_vehicles(self) -> None:
        server = make_server()
        server.active_clients = {
            "vehicle_1": {"samples_count": 10},
            "vehicle_2": {"samples_count": 20},
        }
        server._active_round_id = "round-1"
        server._round_clients = {"vehicle_1", "vehicle_2"}

        server._handle_leave({
            "client_id": "vehicle_2",
            "reason": "graceful_disconnect",
        })

        self.assertIsNone(server._active_round_id)
        self.assertEqual(server._round_clients, set())
        self.assertEqual(set(server.active_clients), {"vehicle_1"})


if __name__ == "__main__":
    unittest.main()
