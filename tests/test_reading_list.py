import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from paperflow.quality import reading_list as reader
from paperflow.store import Job

try:
    from fastapi.testclient import TestClient
    from paperflow.web import build_app
except ImportError:
    build_app = None


class Reading(TestCase):
    def test_all_views_preserve_text_and_per_paper_budget(self):
        pages = ["1 Introduction\n" + "Background research. "*124,
                 "2 Method\n"+"We define y = x for this input. "*215,
                 "3 Results\n"+"The evaluation data was split by author. "*108]
        source = list(reader.windows(pages))
        for mode in reader.VIEWS:
            with self.subTest(mode=mode):
                item = reader.build(pages, mode)
                entries = item["passages"]
                refs = [k["index"] for k in entries]
                self.assertEqual(refs, sorted(set(refs)))
                self.assertLessEqual(len(refs), 15)
                self.assertEqual(item["words"],sum(len(source[i].text.split()) for i in refs))
                if mode in ("limited", "mechanism"):
                    self.assertLessEqual(item["words"], item["reference_words"])
                if mode == "mechanism":
                    base = reader.build(pages, "spread")
                    usual = {row["index"] for row in base["passages"]}
                    self.assertEqual(base["words"], item["reference_words"])
                    self.assertEqual(len(entries), len(usual))
                    self.assertEqual([r["added"] for r in entries], [i not in usual for i in refs])
                    self.assertIsNone(item["model"])
                if mode in ("within","learned","limited"):
                    self.assertTrue(item["model"])
                for row in entries:
                    original = source[row["index"]]
                    self.assertEqual([row[k] for k in ("page","offset","text")],
                                     [original.page,original.offset,original.text])
                self.assertFalse(item["training_authorized"])
                self.assertTrue(item["review_required"])
                self.assertEqual(item["remote_calls"],0)

    def test_degraded_or_missing_sources(self):
        for cases in (([""],"spread"),(["text"],"other")):
            with self.assertRaises(ValueError):
                reader.build(*cases)
        with TemporaryDirectory() as folder, patch.object(reader,"STUDY",Path(folder)):
            self.assertIsNone(reader.build(["still available"],"spread")["model"])
            single = reader.build(["still available"],"mechanism")
            self.assertFalse(single["passages"][0]["added"])
            self.assertFalse(single["annotated_sections"])
            with self.assertRaises(ValueError):
                reader.build(["text"],"learned")

    def test_model_rejected_after_weight_change(self):
        with TemporaryDirectory() as folder:
            target=Path(folder)
            for file in ("first-dev-lists.json","first-dev-model.json"):
                data=reader.read(reader.STUDY/file)
                if "weights" in data:
                    data["weights"][0] += 1
                (target/file).write_text(json.dumps(data),encoding="utf-8")
            with patch.object(reader,"STUDY",target), self.assertRaises(ValueError):
                reader.build(["changed"],"within")

    @skipUnless(build_app,"Web dependencies required")
    def test_task_api_works_without_a_spec_and_changes_no_artifact(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            job=Job.create(root,"dkd",name="reading-test",pdf=b"sample")
            uri="/api/tasks/reading-test/first-read/"
            with TestClient(build_app(root),base_url="http://127.0.0.1") as client:
                self.assertEqual(client.get(uri+"spread").status_code,422)
                job.put("inputs.json", dict(files={"paper":{"sha256":reader.sha(job.paper)}}))
                job.flush()
                files=lambda: {f.name:reader.sha(f) for f in (job.path/"artifacts").iterdir() if f.is_file()}
                before=files()
                self.assertEqual(client.get(uri+"spread").status_code,422)
                control={"dkd":{"task":reader.sha(job.profile.card),"paper":reader.sha(job.paper)}}
                with patch.object(reader,"read",return_value=control), patch.object(
                        reader,"extract",return_value=["no quoted evidence required"]):
                    self.assertEqual(client.get(uri+"invalid").status_code,422)
                    r=client.get(uri+"spread")
                    self.assertEqual(r.status_code,200,r.text)
                    self.assertEqual(r.json()["passages"][0]["text"],"no quoted evidence required")
                    self.assertNotIn(folder,r.text)
                    other=client.get(uri+"mechanism")
                    self.assertEqual(other.status_code,200,other.text)
                    self.assertFalse(other.json()["passages"][0]["added"])
                    self.assertFalse(other.json()["training_authorized"])
                    job.paper.write_bytes(b"different")
                    self.assertEqual(client.get(uri+"mechanism").status_code,422)
                    self.assertEqual(client.get(uri+"spread").status_code,422)
                self.assertEqual(files(),before)
