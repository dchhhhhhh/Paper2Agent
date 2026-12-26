import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from paper_search import allocate
from paperflow.quality.sections import (boundaries, map_windows, display, promote,
                                        spread, title_role, topic, variants)


class SectionNavigation(unittest.TestCase):
    def test_missing_local_ranker_does_not_hide_lexical_navigation(self):
        from paperflow.quality import reading_window
        with TemporaryDirectory() as temp:
            root = Path(temp)
            card = root/"task.json"
            card.write_text('{"experiment":{"method":"test","dataset":"demo"}}',encoding="utf8")
            pages = ["1 Introduction\n"+"start "*200, "2 Method\n"+"core "*900,
                     "3 Experiments\n"+"test "*700, "4 Conclusion\nend"]
            with patch.object(reading_window, "STUDY", root):
                got = reading_window.locate(SimpleNamespace(card=card),pages,2,"core","hash")
            self.assertEqual(got["cache"],"missing")
            self.assertEqual(set(got["orders"]),set("AWIJ"))
            self.assertTrue(got["matches"]["I"])
            for q,rank in got["matches"]["I"]:
                i = got["orders"]["I"][q-1][rank-1]
                self.assertEqual(got["previews"][str(i)]["section"], "method")

    def test_additional_locations_exclude_duplicate_and_overlapping_anchors(self):
        from evidence.accuracy.retrieval.section_score import classify
        samples = [dict(group=i>0,key=v,ids=ids) for i,(v,ids) in enumerate((
            ("a",[1,2]),("a",[1,2]),("b",[2]),("c",[]),("d",[4]),("e",[4,5])))]
        self.assertEqual(list(classify(samples)), [
            "reference","duplicate","overlap","absent","additional","overlap"])

    def test_outline_uses_text_not_fixed_section_numbers(self):
        text = ["1 University of Test\n1 I NTRODUCTION\n"+"words "*250,
                "2. Related work\n"+"2.1. Prior approaches\n"+"words "*120,
                "3. Background\n"+"other "*160,
                "4. Our New Architecture\n"+"model "*170,
                "4.1. Formula\n"+"math "*110,
                "5 E XPERIMENTS\n"+"data "*230,
                "6. Conclusion\n"+"end "*110,
                "References\n"+"references "*110]
        lengths, spans = boundaries(text)
        self.assertEqual(spans, [(sum(lengths[:3]),sum(lengths[:5]),"method"),
                                 (sum(lengths[:5]),sum(lengths[:6]),"experiment")])
        roles = map_windows(text)
        self.assertEqual(roles, ["other"]*6+["method"]*3+["experiment"]*3+["other"]*2)
        self.assertEqual(title_role(None),"unknown")
        self.assertEqual(title_role("D ATA COLLECTION"), "experiment")

    def test_question_roles_use_only_the_wording(self):
        self.assertEqual(topic("Which architecture is used?"),"method")
        self.assertEqual(topic("Which datasets are used?"),"experiment")
        self.assertEqual(topic("How many models are tested on the dataset?"),"other")
        self.assertEqual(topic("Where was this published?"),"other")

    def test_no_evidence_falls_back_without_removing_results(self):
        roles = map_windows(["Abstract\nMethods can be helpful.\n2.1 Subsection\n"+"text "*1700])
        self.assertEqual(set(roles), {"other"})
        rankings = [list(range(len(roles)))]*5
        self.assertEqual(display(roles, rankings), allocate(rankings))
        self.assertEqual(display(roles, rankings, 1), allocate(rankings))
        self.assertEqual(len({j for row in spread(roles) for j in row}), 15)
        with self.assertRaises(ValueError):
            promote([0,0],["method","experiment"],"method")
        with self.assertRaises(ValueError):
            display(roles,rankings[:-1])

    def test_first_round_preserved_and_no_reuse(self):
        roles = ["other"]*5+["experiment"]*7+["method"]*13
        orders = [list(range(len(roles)))]*5
        result = variants(roles, orders, orders)
        for key, rows in result.items():
            self.assertEqual(len({j for row in rows for j in row}), 15, key)
        self.assertEqual([r[0] for r in result["K"]],[r[0] for r in result["G"]])
        for key in "HIJ":
            self.assertTrue(all(roles[i]=="method" for row in result[key][:3] for i in row))
            self.assertTrue(all(roles[i]=="experiment" for row in result[key][3:] for i in row))
        self.assertEqual(promote([0,1,2],["experiment","method","method"],"method",1),[0,1,2])
        self.assertEqual(promote([0,1,2],["experiment","method","method"],"method"),[1,2,0])

    def test_short_documents_have_no_duplicate_per_query(self):
        for n in range(1,21):
            roles = (["method","experiment","other"]*7)[:n]
            orders = [list(range(n))]*5
            for key, rows in variants(roles, orders, orders).items():
                self.assertTrue(all(len(row)==len(set(row))==min(3,n) for row in rows), key)
                self.assertEqual(len({j for row in rows for j in row}),min(15,n),(n,key))


if __name__ == "__main__":
    unittest.main()
