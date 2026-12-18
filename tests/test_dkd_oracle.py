"""Controlled DKD implementations to exercise independent verification."""

import json
import unittest

import torch
import torch.nn.functional as F

from evidence.dkd_step.oracle import verify_components


def candidate(student, teacher, labels, temperature, fault=None):
    one_hot = F.one_hot(labels, student.shape[1]).bool()

    def distributions(logits):
        scaled = logits / temperature
        probs = F.softmax(scaled, dim=1)
        binary = torch.stack(((probs * one_hot).sum(1), (probs * ~one_hot).sum(1)), dim=1)
        conditional = F.softmax(scaled.masked_select(~one_hot).reshape(len(labels), -1), dim=1)
        return binary, conditional

    if fault == "reversed":
        student, teacher = teacher, student
    binary_s, rest_s = distributions(student)
    binary_t, rest_t = distributions(teacher)
    scale = 1 if fault == "no_temperature_square" else temperature**2
    tckd = F.kl_div(binary_s.log(), binary_t, reduction="batchmean") * scale
    if fault == "no_renormalization":
        rest_t = rest_t * binary_t[:, 1:]
        rest_s = rest_s * binary_s[:, 1:]
    row = F.kl_div(rest_s.log(), rest_t, reduction="none").sum(1)
    if fault == "coupled":
        row = row * binary_t[:, 1]
    nckd = row.mean() * scale
    if fault == "detached":
        nckd = nckd.detach()
    if fault == "zero_gradient":
        nckd = nckd.detach() + 0 * student.sum()
    return tckd, nckd


class DKDOracleTests(unittest.TestCase):
    def setUp(self):
        self.student = torch.tensor([[1., -2., 3., -4.], [-5., 6., -2., 5.], [4., 2., -1., -4.]])
        self.teacher = torch.tensor([[6., -1., 3., -4.], [-2., 3., 5., 0.], [0., 4., -3., -2.]])
        self.labels = torch.tensor([0, 3, 1])

    def verify(self, fault=None):
        report = verify_components(lambda *args: candidate(*args, fault=fault), self.student,
                                   self.teacher, self.labels, 4.)
        json.dumps(report, allow_nan=False)
        return report

    def test_passes_without_touching_caller_gradients(self):
        self.student.requires_grad_()
        self.teacher.requires_grad_()
        with torch.no_grad():
            report = self.verify()
        self.assertTrue(report["passed"], report)
        self.assertIsNone(self.student.grad)
        self.assertIsNone(self.teacher.grad)

    def test_float64_toy_fixed_non_target_ratio(self):
        student = 4 * torch.tensor([[2., 1., 1.]], dtype=torch.float64).log()
        for weight, target_kl in [(1., 0.19274475702175753), (4., 0.)]:
            teacher = 4 * torch.tensor([[weight, 3., 1.]], dtype=torch.float64).log()
            report = verify_components(candidate, student, teacher, torch.tensor([0]), 4.)
            self.assertTrue(report["passed"], report)
            self.assertAlmostEqual(report["tckd"]["reference"], 16 * target_kl)
            self.assertAlmostEqual(report["nckd"]["reference"], 16 * 0.13081203594113713)

    def test_cifar_width_batch(self):
        rng = torch.Generator().manual_seed(200)
        s, t = torch.randn(2, 64, 100, generator=rng) * 4
        labels = torch.randint(0, 100, size=(64,), generator=rng)
        report = verify_components(candidate, s, t, labels, 4.)
        self.assertTrue(report["passed"], report)

    def test_detects_wrong_kl_direction_or_missing_temperature_factor(self):
        for fault in ("reversed", "no_temperature_square"):
            with self.subTest(fault=fault):
                report = self.verify(fault)
                self.assertFalse(report["passed"])
                for name in ("tckd", "nckd"):
                    self.assertFalse(report[name]["value_passed"])
                    self.assertFalse(report[name]["gradient_passed"])

    def test_detects_coupling_or_unnormalized_non_targets(self):
        for fault in ("no_renormalization", "coupled"):
            with self.subTest(fault=fault):
                report = self.verify(fault)
                self.assertFalse(report["passed"])
                self.assertTrue(report["tckd"]["passed"])
                self.assertFalse(report["nckd"]["value_passed"])
                self.assertFalse(report["nckd"]["gradient_passed"])

    def test_gradient_checks_detect_correct_values_with_broken_gradients(self):
        for fault in ("detached", "zero_gradient"):
            with self.subTest(fault=fault):
                report = self.verify(fault)
                self.assertFalse(report["passed"])
                self.assertTrue(report["tckd"]["passed"])
                self.assertTrue(report["nckd"]["value_passed"])
                self.assertFalse(report["nckd"]["gradient_passed"])

    def test_bad_labels_and_temperature(self):
        for labels, temp in ((torch.tensor([0, -1, 3]), 4.), (self.labels, 0.), (self.labels, float("nan"))):
            with self.assertRaises(ValueError):
                verify_components(candidate, self.student, self.teacher, labels, temp)


if __name__ == "__main__":
    unittest.main()
