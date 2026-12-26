"""A task is a small atomic journal plus content-addressed local files."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid

from .catalog import PROFILES, read, sha, LIMIT_PDF


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                     sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    with tmp.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    # Windows briefly denies replacement while another tab is reading task.json.
    # Keep atomic visibility. Never truncate the old record or suppress a real failure.
    try:
        for delay in (0.01, 0.02, 0.04, 0.08, 0.16, 0.24, 0.32, None):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if delay is None:
                    raise
                time.sleep(delay)
    finally:
        tmp.unlink(missing_ok=True)


def valid_id(name):
    return bool(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", name))


class Job:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.state = read(self.path/"task.json")
        if self.state["version"] != 1 or self.state["id"] != self.path.name:
            raise ValueError("任务版本或标识不匹配")
        self.profile = PROFILES[self.state["profile"]]

    @classmethod
    def create(cls, root, key, mode="reviewed", fault=False, pdf=None, name=None):
        if key not in PROFILES or mode not in ("live", "reviewed") or type(fault) is not bool:
            raise ValueError("请选择已支持的任务和运行模式")
        if pdf is not None and (not pdf or len(pdf) > LIMIT_PDF):
            raise ValueError("论文为空或超过 32 MiB")
        name = name or key+"-"+uuid.uuid4().hex[:10]
        if not valid_id(name):
            raise ValueError("无效的任务名")
        path = Path(root).resolve()/name
        path.mkdir(parents=True, exist_ok=False)
        state = {"version": 1, "id": name, "created": now(), "profile": key,
                 "mode": mode, "fault": fault, "revision": 0, "status": "created",
                 "stage": "inputs", "events": [], "assets": {}, "issues": [],
                 "upload": pdf is not None, "approvals": {}, "result": None}
        if pdf is not None:
            atomic(path/"upload.pdf", pdf)
        atomic(path/"task.json", canonical(state))
        job = cls(path)
        job.event("inputs", "created", "已创建本地任务，等待材料核对")
        return job

    @property
    def paper(self):
        return self.path/"upload.pdf" if self.state["upload"] else self.profile.required()["paper"]

    def event(self, stage, status, message, **fields):
        record = dict(time=now(), stage=stage, status=status, message=message, **fields)
        self.state.update(stage=stage, status=status, updated=record["time"])
        self.state["events"].append(record)
        self.flush()

    def flush(self):
        atomic(self.path/"task.json", canonical(self.state))

    def path_for(self, name):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
            raise ValueError("无效产物名")
        path = self.path/"artifacts"/name
        if path.resolve() != path:
            raise ValueError("拒绝链接到任务外的文件")
        return path

    def put(self, name, value):
        """Publish only on flush. Incomplete, unreferenced work can be safely retried."""
        data = value if isinstance(value, bytes) else canonical(value)
        digest = hashlib.sha256(data).hexdigest()
        if name in self.state["assets"]:
            if self.state["assets"][name] != digest:
                raise ValueError("已保存的产物不可覆盖 " + name)
            self.file(name)
        else:
            atomic(self.path_for(name), data)
            self.state["assets"][name] = digest
        return digest

    def file(self, name):
        wanted = self.state["assets"].get(name)
        path = self.path_for(name)
        if not wanted or not path.is_file() or sha(path) != wanted:
            raise ValueError("产物缺失或指纹变化 " + name)
        return path

    def has(self, name):
        if name in self.state["assets"]:
            self.file(name)
            return True
        return False

    def get(self, name):
        return read(self.file(name))

    def token(self, name):
        self.file(name)
        return self.state["assets"][name]

    def calls(self):
        rows = []
        for path in sorted((self.path/"calls").glob("*/call.json")):
            try:
                info = read(path)
            except (ValueError, OSError):
                continue
            rows.append({k: info.get(k) for k in ("attempt_id", "stage", "status", "started_utc",
                        "finished_utc", "usage", "cost", "requested_model")})
        return sorted(rows, key=lambda item: item["started_utc"])
