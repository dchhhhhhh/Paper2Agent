"""Local-only Paper2Agent API. All computations use the same on-disk CLI controller."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hashlib
import os
from pathlib import Path
import re
import secrets
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from run_experiment import exclusive_run
from .catalog import LIMIT_PDF, PROFILES, RUNS, read, sha
from .presentation import busy, details, markdown, summarize
from .store import Job, atomic, valid_id
from .workflow import challenge, run

SITE = Path(__file__).parent/"static"
DATA_FIELDS = {"series", "train_data", "test_data", "teacher_weights"}
DATA_LIMIT = 175 * 1024 * 1024


def fail(status, text):
    raise HTTPException(status, text)


def save_missing(job, field, stream):
    """Allow only missing published data members of the exact approved digest; never overwrite."""
    paths = job.profile.required()
    if field not in DATA_FIELDS or field not in paths:
        fail(400, "该材料不能通过此入口补充")
    target = paths[field]
    if target.resolve() != target or target.exists():
        fail(409, "目标文件已存在或是链接，请在本机核对原文件")
    expected = read(Path(__file__).with_name("releases.json"))[job.profile.key][field]
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(".incoming-"+uuid4().hex)
    try:
        digest, size = hashlib.sha256(), 0
        with temp.open("xb") as output:
            while block := stream.read(1024*1024):
                size += len(block)
                if size > DATA_LIMIT:
                    fail(413, "单个材料超过大小限制")
                output.write(block)
                digest.update(block)
        if digest.hexdigest() != expected:
            fail(422, "材料的 SHA-256 不匹配，未安装文件")
        try:
            os.link(temp, target)
        except FileExistsError:
            fail(409, "文件已经存在，未覆盖")
    finally:
        temp.unlink(missing_ok=True)


class Desk:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paperflow")
        self.pending = set()
        self.guard = Lock()

    def job(self, name):
        path = self.root/name
        if (not valid_id(name) or path.resolve() != path or not (path/"task.json").is_file()
                or (path/"task.json").resolve().parent != path):
            fail(404, "任务不存在")
        return Job(path)

    def active(self, name):
        with self.guard:
            return name in self.pending

    def idle(self, job):
        if self.active(job.path.name) or busy(job.path) or busy(job.path/"training"):
            fail(409, "已有任务在运行，请等待本阶段结束")

    def jobs(self):
        rows = []
        for path in self.root.iterdir():
            if valid_id(path.name) and path.is_dir() and (path/"task.json").is_file():
                try:
                    rows.append(summarize(self.job(path.name), self.active(path.name)))
                except (ValueError, KeyError, OSError, HTTPException):
                    continue
        return sorted(rows, key=lambda row: (row["updated"], row["created"]), reverse=True)

    def enqueue(self, job, *, train=False, through="gate"):
        name = job.path.name
        with self.guard:
            if name in self.pending or busy(job.path) or busy(job.path/"training"):
                fail(409, "同一任务不能重复启动")
            self.pending.add(name)

        def dispatch():
            try:
                run(job.path, train=train, through=through)
            finally:
                with self.guard:
                    self.pending.discard(name)

        self.pool.submit(dispatch)
        return {"id": name}


def build_app(root=RUNS, *, studies=None):
    desk = Desk(root)
    token = secrets.token_urlsafe(32)

    @asynccontextmanager
    async def lifespan(_):
        yield
        desk.pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.desk = desk

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.headers.get("host", "").lower()
        if not re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?", host):
            return JSONResponse({"detail": "仅支持本机访问"}, status_code=403)
        origin = request.headers.get("origin")
        if (origin and origin != "http://"+host) or request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "拒绝跨站请求"}, status_code=403)
        if request.method not in {"HEAD", "GET"}:
            supplied = request.headers.get("x-paperflow", "")
            if not secrets.compare_digest(supplied.encode(), token.encode()):
                return JSONResponse({"detail": "请刷新页面后重试"}, status_code=403)
            length = request.headers.get("content-length", "")
            maximum = DATA_LIMIT if request.url.path.endswith("/material") else LIMIT_PDF
            if (not length.isdecimal() or int(length) > maximum + 65536
                    or "transfer-encoding" in request.headers):
                return JSONResponse({"detail": "文件太大或缺少长度"}, status_code=413)
        response = await call_next(request)
        response.headers.update({
            "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin",
            "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                       "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; "
                                       "object-src 'self'; form-action 'self'"})
        return response

    @app.exception_handler(ValueError)
    def validation_error(_, exc):
        return JSONResponse({"detail": str(exc)[:180]}, status_code=422)

    @app.exception_handler(RuntimeError)
    def busy_error(_, exc):
        return JSONResponse({"detail": "操作暂时受阻，请检查任务状态和运行记录"}, status_code=409)

    @app.get("/")
    def index():
        return FileResponse(SITE/"index.html")

    app.mount("/assets", StaticFiles(directory=SITE), name="assets")

    @app.get("/api/desk")
    def overview():
        return {"token": token, "profiles": [p.public() for p in PROFILES.values()], "tasks": desk.jobs()}

    @app.get("/api/quality")
    def quality():
        from .quality.dashboard import overview as study_overview
        return study_overview(studies)

    @app.get("/api/tasks/{name}")
    def task(name: str):
        return details(desk.job(name), desk.active(name))

    @app.post("/api/tasks", status_code=202)
    def new(profile: str = Form(...), mode: str = Form("reviewed"), fault: bool = Form(False),
            through: str = Form("gate"), paper: UploadFile | None = File(None)):
        if through not in {"review", "gate", "first_check"}:
            fail(422, "无效的停止位置")
        data = paper.file.read(LIMIT_PDF+1) if paper and paper.filename else None
        job = Job.create(desk.root, profile, mode, fault, data)
        job.state["requested_stop"] = through
        job.flush()
        return desk.enqueue(job, through=through)

    @app.post("/api/tasks/{name}/material", status_code=202)
    def material(name: str, field: str = Form(...), file: UploadFile | None = File(None)):
        job = desk.job(name)
        desk.idle(job)
        with exclusive_run(job.path):
            job = desk.job(name)
            if job.has("inputs.json") or job.state["status"] != "waiting_for_input":
                fail(409, "仅能在初次核对材料时补充输入")
            if field == "paper":
                if file and file.filename:
                    data = file.file.read(LIMIT_PDF+1)
                    if not data or len(data) > LIMIT_PDF:
                        fail(422, "PDF 为空或太大")
                    atomic(job.path/"upload.pdf", data)
                    job.state["upload"] = True
                else:
                    job.state["upload"] = False
            elif file and file.filename:
                save_missing(job, field, file.file)
            else:
                fail(400, "请选择本地材料")
            job.event("inputs", "created", "材料已补充，重新核对")
        return desk.enqueue(job, through=job.state.get("requested_stop", "gate"))

    @app.post("/api/tasks/{name}/action", status_code=202)
    def action(name: str, command: str = Form(...)):
        job = desk.job(name)
        desk.idle(job)
        if command in ("challenge", "gradient"):
            if not job.has("permit.json") or job.state["fault"]:
                fail(409, "请选择已通过检查的普通任务")
            variant = "gradient" if command == "gradient" else "standard"
            return desk.enqueue(challenge(job.path, variant=variant), through="first_check")
        if job.state["status"] == "completed":
            fail(409, "已完成的运行保留原样")
        if command == "train":
            if not job.has("permit.json"):
                fail(409, "需要先通过当前版本全部训练前检查")
            return desk.enqueue(job, train=True)
        if command == "continue":
            stop = job.state.get("requested_stop", "gate") if not job.has("inputs.json") else "gate"
            return desk.enqueue(job, through=stop)
        fail(400, "不支持的操作")

    @app.get("/api/tasks/{name}/evidence/{key}")
    def context(name: str, key: str):
        from .quality.reading_window import inspect_page
        return inspect_page(desk.job(name),key)

    @app.get("/api/tasks/{name}/first-read/{mode}")
    def reading_list(name: str, mode: str):
        from .quality.reading_list import for_task
        return for_task(desk.job(name),mode)

    @app.get("/api/tasks/{name}/paper")
    def paper(name: str):
        job = desk.job(name)
        if not job.has("inputs.json") or sha(job.paper) != job.get("inputs.json")["files"]["paper"]["sha256"]:
            fail(409, "请先核对 PDF 版本")
        return FileResponse(job.paper, media_type="application/pdf", filename=job.profile.key+".pdf",
                            content_disposition_type="inline")

    @app.get("/api/tasks/{name}/assets/{file}")
    def artifact(name: str, file: str, inline: bool = False):
        job = desk.job(name)
        if not re.fullmatch(r"(?:r[0-2](?:\.source|\.checks)?|inputs|draft|review|spec|clean|result|permit)"
                            r"\.(?:json|py|diff)", file) or not job.has(file):
            fail(404, "未找到该产物")
        return FileResponse(job.file(file), media_type="text/plain", filename=file,
                            content_disposition_type="inline" if inline else "attachment")

    @app.get("/api/tasks/{name}/report")
    def report(name: str):
        return Response(markdown(desk.job(name)), media_type="text/markdown",
                        headers={"Content-Disposition": f'attachment; filename="{name}.md"'})

    @app.get("/api/tasks/{name}/kit")
    def kit(name: str):
        from .handoff import archive
        job = desk.job(name)
        desk.idle(job)
        if not job.has("permit.json"):
            fail(409, "只有通过验证的实现能导出复现包")
        with exclusive_run(job.path):
            return Response(archive(desk.job(name)), media_type="application/zip",
                            headers={"Content-Disposition": f'attachment; filename="{name}-cpu.zip"'})

    return app


def serve(root, port, *, studies=None):
    import uvicorn
    uvicorn.run(build_app(root, studies=studies), host="127.0.0.1", port=port,
                log_level="warning", access_log=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUNS)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--studies", type=Path, help="Optional local read-only quality study directory")
    args = parser.parse_args()
    serve(args.root, args.port, studies=args.studies)
