"""Choose the pinned archive or a verified local parent explicitly, never by directory guessing."""
from dataclasses import dataclass
from pathlib import Path

from paperflow.catalog import ROOT, read, sha
from .pairs import need


@dataclass(frozen=True)
class Origin:
    model: str
    permit: str
    result: str
    inputs: dict
    scoring: dict
    training: Path


def lineage(profile, base=None):
    need(profile in ("dkd", "itransformer"), "Unknown training profile")
    if base is None:
        archive = ROOT/"evidence/p0_live"/profile
        training = archive/"training"
        permission = read(archive/"permit.json")
        artifact = archive/f"r{permission['revision']}.py"
        grant = archive/"permit.json"
        final = archive/"result.json"
        inputs = read(archive/"inputs.json")
    else:
        from paperflow.store import Job
        from paperflow.training import current
        from paperflow.validation import permit
        job = Job(base)
        need(job.profile.key == profile and job.state["status"] == "completed", "Wrong or incomplete local job")
        permission = permit(job)
        need(permission == job.get("permit.json"), "Local admission evidence changed")
        artifact = job.file(f"r{permission['revision']}.py")
        grant = job.file("permit.json")
        final = job.file("result.json")
        inputs = job.get("inputs.json")
        training = current(job)
    result = read(final)
    need(result["status"] == result["audit"]["status"] == "verified"
         and permission["model_sha256"] == result["model_sha256"] == sha(artifact)
         and result["permit_sha256"] == sha(grant), "Mismatched parent result")
    if profile == "dkd":
        for name in ("inputs.json", "frozen.json"):
            need(result["files"][name] == sha(training/name), "Previous training evidence changed")
    return Origin(sha(artifact), sha(grant), sha(final), inputs, result, training)
