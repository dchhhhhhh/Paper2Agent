"""The deployment route must not train or select from the comparison arms."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock, TestCase

from paperflow.quality import dkd_sixty as student


class IndependentDelivery(TestCase):
    def test_missing_ancestor_is_not_trained_in_verify(self):
        with TemporaryDirectory() as temp, mock.patch.object(student.one, "continue_path"), \
             mock.patch.object(student.schedule, "train") as train:
            with self.assertRaises(ValueError):
                student.prefix(None, Path(temp), True)
            train.assert_not_called()

    def test_only_the_constant_ancestors(self):
        with TemporaryDirectory() as temp, mock.patch.object(student.one, "continue_path") as warm, \
             mock.patch.object(student.schedule, "train") as train:
            folder = Path(temp)
            j = object()
            src = student.one.folder(folder, 24, "flat")
            src.mkdir(parents=True)
            (src/"freeze.json").touch()
            plateau = student.one.folder(folder, 44, "plateau")
            plateau.mkdir(parents=True)
            (plateau/"study.json").touch()
            student.prefix(j, folder, False)
            warm.assert_called_once_with(j, folder, 20, False)
            self.assertEqual(train.call_args_list, [
                mock.call(j, folder, "plateau", end=44, resume=True),
                mock.call(j, folder, "flat", end=48, resume=False)])

    def test_no_shortcut_to_the_test_images_from_an_open_study(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertFalse(student.guard(root, "long", False).exists())
            with self.assertRaises(ValueError):
                student.guard(root, "short", True)
            other = root/"length/short"
            other.mkdir(parents=True)
            (other/"study.json").touch()
            with self.assertRaises(ValueError):
                student.guard(root, "long", False)
            (root/"length/lock.json").touch()
            with self.assertRaises(ValueError):
                student.guard(root, "short", False)
