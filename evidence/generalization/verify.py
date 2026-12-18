"""Post-analysis arithmetic controls. Never imported by the agent or a trainer."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from metric_contract import score
from paper_analysis import inspect_evidence, read_paper, request_text
from task_input import load_plan

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CARDS = ROOT / "examples/reproducebench"


def metric(name):
    return load_plan(CARDS/name/"task.json").experiment["metric"]


def check_archives():
    matches = {}
    for name in ("dkd", "simvp", "tdgnn"):
        card = CARDS/name/"task.json"
        task = load_plan(card)
        state = json.loads((HERE/name/"result.json").read_text(encoding="utf-8"))
        draft = json.loads((HERE/name/"draft.json").read_text(encoding="utf-8"))
        pages = read_paper(task)
        for field, data in (("card", card.read_bytes()), ("paper", task.paper_path.read_bytes()),
                            ("prompt", request_text(task, pages).encode("utf8"))):
            if hashlib.sha256(data).hexdigest() != state[field+"_sha256"]:
                raise ValueError(f"{name} {field} changed; check PDF version and text extraction")
        evidence = inspect_evidence(draft, pages)
        if evidence != state["evidence"] or not all(row["located"] for row in evidence.values()):
            raise ValueError(f"{name} quotation mismatch")
        matches[name] = {"pages": len(pages), "located": len(evidence),
                         "open_questions": len(draft["open_questions"])}
    return matches


def dkd_control():
    # Change only the teacher's target score, holding the non-target ratio fixed.
    def parts(values):
        weights = np.exp((4 * np.log(values)) / 4)
        p = weights / weights.sum()
        return np.array([p[0], p[1:].sum()]), p[1:] / p[1:].sum()
    student = parts([2, 1, 1])
    rows = []
    for teacher in ([1, 3, 1], [4, 3, 1]):
        rows.append([float(np.sum(p * np.log(p/q))) for p, q in zip(parts(teacher), student)])
    np.testing.assert_allclose(rows, [[0.1927447570, 0.1308120359], [0, 0.1308120359]], atol=1e-9)
    accuracy = score(metric("dkd"), [[1, 0], [0, 1], [1, 0]], [0, 1, 1])
    np.testing.assert_allclose(accuracy["value"], 200/3)
    return {"raw_target_and_non_target_kl": rows, "three_sample_accuracy_percent": accuracy["value"]}


def simvp_control():
    # A single 1x1 linear filter mixing frames 1 and 10 at a fixed pixel.
    x = np.zeros((2, 10, 1, 3, 3))
    x[0, [0, 9], 0, 1, 2] = [1, 2]
    weights = np.zeros(10)
    weights[[0, 9]] = [1, 3]
    def pointwise(tensor):
        answer = np.einsum("btchw,t->bhw", tensor, weights)
        np.testing.assert_equal(np.count_nonzero(answer), 1)
        return float(answer[0, 1, 2])
    values = [pointwise(x), pointwise(x[:, ::-1])]
    np.testing.assert_equal(values, [7, 5])
    target = np.zeros((3, 10, 1, 64, 64))
    prediction = target.copy()
    prediction[2, 0, 0, 0, 0] = 1
    frame = score(metric("simvp"), prediction, target)
    pixel = score({"name": "MSE", "reduction": "element_mean"}, prediction, target)
    chunks = [score(metric("simvp"), a, b) for a, b in zip(np.split(prediction, [2]), np.split(target, [2]))]
    combined = sum(r["numerator"] for r in chunks) / sum(r["count"] for r in chunks)
    np.testing.assert_allclose([frame["value"], combined, frame["value"]/pixel["value"]], [1/30, 1/30, 4096])
    return {"pointwise_before_after": values, "per_frame": frame["value"], "per_pixel": pixel["value"]}


def tdgnn_control():
    # Four-cycle, self-loops, L=2, K=3. Independent distance masks by node index.
    identity = np.eye(4)
    ring = np.roll(identity, 1, 0) + np.roll(identity, -1, 0)
    a = (identity + ring) / 3
    h1 = (identity + ring) * (a + a@a + a@a@a)
    h2 = (identity + np.roll(identity, 2, 0)) * (a@a + a@a@a)
    z = identity + 2*h1 + 3*h2
    np.testing.assert_allclose(27*np.stack([h1[0], h2[0], z[0]]),
                               [[25,22,0,22], [16,0,12,0], [125,44,36,44]])
    mask = np.array([False, False, True, True])
    logits = np.array([[1,0], [1,0], [1,0], [0,1]])
    scores = [score(metric("tdgnn"), logits, y, mask=mask)["value"]
              for y in ([0,0,0,0], [1,1,0,0])]
    np.testing.assert_equal(scores, [0.5, 0.5])
    return {"weighted_first_row": z[0].tolist(), "changed_labels_outside_test_mask": scores}


def traffic_control():
    from verify_run import audit
    folder = ROOT/"runs/quality_reviewed_01/fit"
    old = audit(folder, ROOT/"examples/itransformer_traffic/task.json")
    forecast = np.load(folder/"predictions.npy", mmap_mode="r", allow_pickle=False)
    raw = np.load(folder/"test_truth_series.npy", mmap_mode="r", allow_pickle=False)
    truth = np.lib.stride_tricks.sliding_window_view(raw, forecast.shape[1], axis=0).swapaxes(1,2)
    generic = score(metric("forecast"), forecast, truth)
    np.testing.assert_equal(generic["count"], old["test_elements"])
    np.testing.assert_allclose(generic["value"], old["test_mse"], rtol=0, atol=1e-12)
    return {"audit": old["status"], "test_elements": generic["count"],
            "original": old["test_mse"], "generic": generic["value"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", action="store_true", help="Check PDF, prompt and source locations")
    parser.add_argument("--traffic", action="store_true", help="Requires prior local Traffic arrays and CSV")
    args = parser.parse_args()
    results = {"synthetic_only": {"dkd": dkd_control(), "simvp": simvp_control(), "tdgnn": tdgnn_control()}}
    if args.papers:
        results["paper_checks"] = check_archives()
    if args.traffic:
        results["traffic_regression"] = traffic_control()
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
