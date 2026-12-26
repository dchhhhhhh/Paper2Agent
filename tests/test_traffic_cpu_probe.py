import io
import copy
from unittest import TestCase, mock

import torch
import traffic_cpu_probe as probe


class TrafficCPUProbe(TestCase):
    def test_uneven_micro_batches_match_one_full_batch_without_dropout(self):
        net = torch.nn.Linear(3, 2).double()
        ref = copy.deepcopy(net)
        x = torch.arange(15, dtype=torch.float64).reshape(5, 3) / 20
        target = torch.ones(5, 2, dtype=torch.float64)
        optimizer = torch.optim.Adam(net.parameters())
        full = torch.optim.Adam(ref.parameters())
        actual = probe.advance(net, optimizer, x, target, 2)
        loss = torch.nn.functional.mse_loss(ref(x), target)
        loss.backward()
        full.step()
        self.assertAlmostEqual(actual, loss.item(), places=12)
        for p, q in zip(net.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad)
            torch.testing.assert_close(p, q)
            self.assertEqual(optimizer.state[p]["step"].item(), 1)

    def test_invalid_source_parser_stops_after_training_and_validation_prefix(self):
        stream = io.BytesIO(b"bad\n" * (1 + 12280 + 103) + b"unread\n")
        stream.close = mock.Mock()
        path = mock.Mock()
        path.open.return_value = stream
        with self.assertRaisesRegex(ValueError, "prefix"):
            probe.prefix(path)
        self.assertEqual(stream.read(), b"unread\n")

    def test_ten_epoch_estimate_counts_last_short_batch(self):
        data = probe.budget([2, 4], [1, 3])
        self.assertEqual((data["steps_per_epoch"], data["validation_batches_per_epoch"]), (756, 416))
        self.assertAlmostEqual(data["train_validation_hours_mean"], 10 * (756*3 + 416*2) / 3600)

    def test_probe_rejects_invalid_micro_batch_before_data_loading(self):
        with self.assertRaises(ValueError):
            probe.probe(0)
