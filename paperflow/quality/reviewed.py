"""The generated verifier is inert until its exact source and public contract are reviewed."""
from ..catalog import ROOT, read, sha, PROFILES

HERE = ROOT/"evidence/accuracy/width"
APPROVED = "755881a4124a97c117238df2e34708acfb463b6b6d42351e7b3d072a840da8c9"
INTERFACE = "3421961d03401b592f508f0467531c3a526a3b29fadf20874ad3ff9fc9fbcdc6"
EXTRACT = "1d5163ad6aaf788970b23df2ac6b8aadb6f3f0acac9231fddf5ac3ea9b40098e"
COVERAGE = frozenset("""contract repeat permutation isolation translation scale participation
mse_gradient shared_affines history embedding_locality attention1 ffn1 postnorm1 attention2
ffn2 postnorm2 depth_projection""".split())


def approved_verifier(width):
    if width not in (128,256):
        raise ValueError("This extension admits only two pre-registered widths")
    source = HERE/"second/verifier.py"
    metadata = read(source.with_name("freeze.json"))
    mechanisms = read(HERE/"extract/freeze.json")
    pins = read(ROOT/"paperflow/releases.json")["itransformer"]
    if not (sha(source) == metadata["artifact"] == APPROVED and
            sha(HERE/"api.json") == metadata["interface"] == mechanisms["interface"] == INTERFACE and
            sha(HERE/"extract/mechanisms.json") == mechanisms["artifact"] == EXTRACT and
            metadata["paper"] == pins["paper"] == mechanisms["paper"] and
            metadata["card"] == pins["task"] == mechanisms["card"] == sha(PROFILES["itransformer"].card)):
        raise ValueError("Generated verifier or its evidence changed")
    return source, APPROVED, COVERAGE
