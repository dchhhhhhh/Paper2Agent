"""One approved CPU job per worker. No model credentials or remote calls here."""
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paperflow.store import Job, atomic, canonical
from paperflow.validation import measure, permit


def main():
    action, folder, result = sys.argv[1:]
    job = Job(folder)
    if action == "verify":
        output = measure(job)
    elif action == "train":
        from paperflow.training import train
        if job.get("permit.json") != permit(job):
            raise ValueError("训练许可与当前任务不符")
        output = train(job)
    else:
        raise ValueError("Unknown CPU worker task")
    atomic(Path(result), canonical(output))


if __name__ == "__main__":
    main()
