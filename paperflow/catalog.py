"""Two reviewed releases. These descriptors bind evidence, never implement checks."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from task_input import load_plan

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "examples/reproducebench"
TRAFFIC = ROOT / "examples/itransformer_traffic"
ARCHIVE = ROOT / "evidence/auto_verification"
RUNS = ROOT / ".paperflow"
LIMIT_PDF = 32 * 1024 * 1024


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rel(path):
    path = Path(path)
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name


@dataclass(frozen=True)
class Profile:
    key: str
    title: str
    scope: str
    folder: str
    settings: Path
    candidate: Path
    entry: str
    # Stable topics of the released verifier, in its archived plan order.
    topics: tuple[tuple[str, str, str], ...]

    @property
    def card(self):
        return BENCH / self.folder / "task.json"

    @property
    def api(self):
        return self.card.with_name("verification_api.json")

    @property
    def release(self):
        return ARCHIVE / self.key

    @property
    def program(self):
        return self.release / "mechanisms/verifier.py"

    @property
    def original(self):
        return self.release / "extract/mechanisms.json"

    def public(self):
        return dict(key=self.key, title=self.title, scope=self.scope,
                    experiment=read(self.card)["experiment"], paper=read(self.card)["paper_url"],
                    config=read(self.settings), inputs=read(self.card)["inputs"])

    def required(self):
        task = load_plan(self.card)
        paths = {"task": self.card, "paper": task.paper_path, "api": self.api, "config": self.settings,
                 "verifier": self.program, "mechanisms": self.original, "base": self.candidate,
                 "extract_freeze": self.original.parent/"freeze.json",
                 "verifier_freeze": self.program.parent/"freeze.json", **task.resources}
        if self.key == "itransformer":
            loader = TRAFFIC/"materials/itransformer_loader"
            paths.update(execution_card=TRAFFIC/"task.json", loader_data=loader/"data_provider/data_loader.py",
                         loader_time=loader/"utils/timefeatures.py")
        else:
            paths["step"] = self.card.with_name("step.json")
        return paths


PROFILES = {p.key: p for p in (
    Profile("itransformer", "iTransformer · Traffic-96", "宽度 32，2 层 2 头，10 轮 CPU",
            "forecast", TRAFFIC/"cpu_first_run.json", ROOT/"runs/quality_reviewed_01/model.py",
            "Forecaster", (
                ("scale", "历史统计与尺度还原", "history affine"),
                ("tokens", "变量表征与时间顺序", "permutation embedding early token_local token_order"),
                ("attention", "自注意力的作用轴", "attention1 attention2 interaction replication"),
                ("block", "编码块与残差", "att_residual1 att_residual2 feature_norm ff_width1 ff_width2 "
                 "ff_shared1 ff_shared2 ff_curve1 ff_curve2 ff_residual1 ff_residual2 recurrence depth"),
                ("forecast", "多步预测与输出", "readout contract mse_gradient batch repeat trace_agreement"),
            )),
    Profile("dkd", "DKD · CIFAR-100", "ResNet32×4 → ResNet8×4，1 轮 CPU",
            "dkd", BENCH/"dkd/cpu.json", ROOT/"evidence/dkd_step/generated/candidate.py",
            "dkd_components", (
                ("target", "目标类蒸馏 TCKD", "TCKD grad_TCKD T_mass edge_TCKD edge_grad_TCKD"),
                ("other", "非目标类蒸馏 NCKD", "NCKD grad_NCKD N_target_zero student_exclude edge_NCKD "
                 "edge_grad_NCKD edge_N_target_zero edge_exclusion"),
                ("separate", "两项蒸馏的解耦", "teacher_decouple KD_chain grad_KD_chain"),
                ("temperature", "温度和损失尺度", "temperature row_shift"),
                ("direction", "散度方向与批次归约", "interface TCKD NCKD grad_TCKD grad_NCKD row_mean "
                 "batch_repeat edge_KD_chain edge_grad_KD_chain"),
            )),
)}


def inspect_inputs(profile, upload=None):
    """Validate every input before calling a model, deserializing weights or running code."""
    pins = read(Path(__file__).with_name("releases.json"))[profile.key]
    paths = profile.required()
    issues, files = [], {}
    for key, path in paths.items():
        if key == "paper" and upload is not None:
            path = upload
        try:
            if not path.is_file():
                raise ValueError("缺少文件")
            if key == "paper" and path.stat().st_size > LIMIT_PDF:
                raise ValueError("论文超过 32 MiB")
            if sha(path) != pins[key]:
                raise ValueError("与已核对的文件版本不一致")
        except (ValueError, OSError) as exc:
            issues.append({"field": key, "file": rel(paths[key]), "reason":
                           str(exc) if isinstance(exc, ValueError) else "无法读取材料"})
        else:
            files[key] = {"file": rel(paths[key]), "sha256": pins[key]}
    if issues:
        return {"issues": issues, "files": files}
    old = read(paths["extract_freeze"])
    check = read(paths["verifier_freeze"])
    for doc in (old, check):
        for key, tag in (("api", "api"), ("task", "card"), ("paper", "paper")):
            if doc[tag+"_sha256"] != pins[key]:
                raise ValueError("验证器与论文、任务或接口不匹配")
    if (old["artifact_sha256"] != check["spec_sha256"] or old["artifact_sha256"] != pins["mechanisms"]
            or check["artifact_sha256"] != pins["verifier"] or check["phase"] != "mechanisms"):
        raise ValueError("独立验证器来源有误")
    api, cfg = read(profile.api), read(profile.settings)
    if any(cfg.get(k) != v for k, v in api.get("config", {}).items()):
        raise ValueError("CPU 配置超过独立验证器适用范围")
    return {"issues": [], "files": files, "scope": profile.scope,
            "paper_source": "upload" if upload else "card"}
