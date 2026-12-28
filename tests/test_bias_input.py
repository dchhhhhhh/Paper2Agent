import unittest
from evidence.accuracy.retrieval.bias_input import adapt
from paperflow.store import signature


class CourseMatrix(unittest.TestCase):
    def test_nested_digest_is_the_only_difference(self):
        scores = [[i, i*.2] for i in range(6)]
        info = {"passages":2, "key":"expected"}
        raw = dict(info=info, scores=scores, digest=signature(scores))
        item = adapt(raw, info)
        self.assertEqual(item["info"].pop("digest"), raw["digest"])
        self.assertEqual(item, raw)
        self.assertNotIn("digest", info)
        for wrong in (dict(raw,digest="bad"), dict(raw,info=dict(info,key="old")),
                      dict(raw,scores=scores[1:],digest=signature(scores[1:]))):
            with self.assertRaises(ValueError):
                adapt(wrong, info)
