"""Test the copy-only review rule independently of model code, including denial cases."""
from unittest import TestCase
from evidence.matched_controls.record_guard import checked_namespace, guarded_inspection

PROGRAM="""class Item:
    pass

def copy_one(entries):
    for original in entries:
        other=Item()
        vars(other).update(vars(original))
        return other
"""


class GuardTests(TestCase):
    def test_loop_copies_the_plain_record_only(self):
        note=guarded_inspection(PROGRAM)
        self.assertEqual(note["record"],"Item")
        self.assertEqual(note["sites"],[7])
        env=checked_namespace(PROGRAM,note["record"])
        a=env["Item"]()
        a.channels=[1]
        result=env["copy_one"]([a])
        self.assertIsNot(a,result)
        self.assertIs(a.channels,result.channels)
        result.channels=None
        self.assertEqual(a.channels,[1])

    def test_no_other_owner_type_or_subclass(self):
        env=checked_namespace(PROGRAM,"Item")
        derived=type("Sub",(env["Item"],),{})
        same_name=type("Item",(),{})
        for value in (self,object(),derived(),same_name(),RuntimeError,None):
            with self.assertRaises(TypeError):
                env["copy_one"]([value])

    def test_unsupported_uses_are_not_permitted(self):
        for code in ["vars()", "vars(other)", "y=vars(other)", "vars(other).update({})",
                     "vars(other).update(vars(original), other=3)", "alias=vars",
                     "from os import name", "print('hi')","import torch\ntorch.save(1,'x')"]:
            with self.subTest(code=code),self.assertRaises(ValueError):
                guarded_inspection(PROGRAM+"\n"+code)

    def test_ambiguous_or_substituted_type_rejected(self):
        for code in ["class Second:\n    pass", "Item = object", "def x(Item): pass"]:
            with self.assertRaises(ValueError):
                guarded_inspection(PROGRAM+"\n"+code)
        with self.assertRaises(ValueError):
            guarded_inspection(PROGRAM.replace("other=Item()","other=original"))
