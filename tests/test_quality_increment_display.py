from copy import deepcopy
from unittest import TestCase, mock

from paperflow.quality import increment_display as panel
from paperflow.quality.dashboard import ARCHIVE, source


class IncrementPanel(TestCase):
    def test_same_samples_grouped_by_model_and_by_signal(self):
        result = panel.summary(ARCHIVE)
        self.assertEqual(result["grouped"], [6, 21])
        self.assertEqual([x["now"] for x in result["networks"]], [22, 20, 42])
        self.assertEqual([x["pending"] for x in result["scales"]], [0, 0, 6])

    def test_invalid_inputs_are_not_displayed_as_improvement(self):
        record = source(ARCHIVE, "transfer/increment-summary.json")
        for key in ("counts", "paired", "changes", "clean"):
            temp = deepcopy(record)
            if key == "counts":
                temp["network-fault"]["after"]["exact"] += 1
            elif key == "paired":
                temp["grouped"]["disagree"][1] = 1
            elif key == "changes":
                temp["conv-fault"]["changes"][1] = 999
            else:
                temp["network-correct"]["after"]["quiet"] = 23
            with self.subTest(key), mock.patch.object(panel, "source", return_value=temp):
                with self.assertRaises(ValueError):
                    panel.summary(ARCHIVE)
        with mock.patch.object(panel, "source", return_value=None):
            self.assertIsNone(panel.summary(ARCHIVE))
