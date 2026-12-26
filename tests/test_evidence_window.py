from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from paperflow.quality import reading_window as window
from paperflow.store import Job

try:
    from fastapi.testclient import TestClient
    from paperflow.web import build_app
except ImportError:
    build_app=None


class PageWindow(unittest.TestCase):
    def test_casefold_keeps_printed_spelling(self):
        text=window.excerpt("This is Straße and a ﬁnal result","sTRASSE")
        self.assertEqual(text["match"],"Straße")
        self.assertEqual(text["occurrences"],1)
        self.assertIn("final",text["suffix"])
        self.assertEqual(window.excerpt("here now here","here")["occurrences"],2)
        with self.assertRaises(ValueError):
            window.excerpt("another page","missing")

    def test_hit_must_be_on_the_right_page(self):
        pieces=list(window.windows(["one","one","other"]))
        rows=[[0,2],[2,1],[2],[2],[0]]
        self.assertEqual(window.hit(rows,pieces,2,"one"),[[2,2]])
        with self.assertRaises(ValueError):
            window.hit([[0,0]]*5,pieces,1,"one")

    def test_ranked_previews_are_local_deduplicated_and_page_bound(self):
        parts=list(window.windows(["Other uses of Straße", "The Straße reference", "Third", "Not selected"]))
        data=window.previews(parts,{"A":[[0,2]]*5,"G":[[1,2]]*5},2,"STRASSE")
        self.assertEqual(set(data),{"0","1","2"})
        self.assertNotIn("Not selected",str(data))
        self.assertEqual(data["0"]["match"],"")
        self.assertEqual(data["1"]["match"],"Straße")
        self.assertEqual(data["2"]["page"],3)
        for rows in ([[1,2,3,0]]*5,[[4]]*5,[[True]]*5):
            with self.assertRaises(ValueError):
                window.previews(parts,{"A":rows},2,"reference")

    @unittest.skipUnless(build_app,"Install web dependencies for API tests")
    def test_read_only_local_route(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            job=Job.create(root,"dkd",name="test-paper",pdf=b"synthetic")
            job.put("inputs.json",dict(files={"paper":{"sha256":"abcdef"}}))
            job.put("spec.json",dict(profile="dkd",inputs_sha256=job.token("inputs.json"),
                                    mechanisms=[dict(id="target",page=1,anchor="one")]))
            job.flush()
            tree={p.name:p.read_bytes() for p in (job.path/"artifacts").iterdir() if p.is_file()}
            with TestClient(build_app(root),base_url="http://127.0.0.1") as client:
                uri="/api/tasks/test-paper/evidence/"
                self.assertEqual(client.get(uri+"unknown").status_code,422)
                self.assertEqual(client.get(uri+"target").status_code,422)
                profile={"dkd":{"task":"abcdef","paper":"abcdef"}}
                with patch.object(window,"sha",return_value="abcdef"), \
                     patch.object(window,"read",return_value=profile), \
                     patch.object(window,"extract",return_value=["one example"]), \
                     patch.object(window,"locate",return_value=dict(matches={"A":[]})):
                    reply=client.get(uri+"target")
                    self.assertEqual(reply.status_code,200,reply.text)
                    data=reply.json()
                    self.assertEqual(data["text"]["match"],"one")
                    self.assertFalse(data["training_authorized"])
                    self.assertTrue(data["review_required"])
                    self.assertEqual(data["remote_calls"],0)
            self.assertEqual(tree,{p.name:p.read_bytes() for p in (job.path/"artifacts").iterdir() if p.is_file()})
