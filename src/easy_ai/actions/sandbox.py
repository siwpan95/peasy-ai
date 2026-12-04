"""沙箱：路径收容、环境变量清洗、子进程执行。

能力边界（重要，别当成内核级隔离）：
- **提供**：路径必须落在 root 内（含符号链接逃逸检查）、环境变量白名单、
  子进程超时与输出截断、``shell=False`` 强制 list argv。
- **不提供**：文件系统命名空间、网络命名空间、CPU/内存配额。
  ``network=False`` 只是注入阻断型代理变量并配合内置 HTTP 工具的域名白名单，
  不是真正的网络隔离；要强隔离得靠容器或 Windows Job Object，属于部署层。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from ..kernel.errors import PolicyDenied

_WINDOWS_RESERVED = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}
_DRIVE_RELATIVE = re.compile(r"^[A-Za-z]:(?![\\/])")
_ADS_RE = re.compile(r"^[^:]+:[^\\/]+$")  # file.txt:stream，仅拦文件名层


def _is_windows() -> bool:
    return os.name == "nt"


@dataclass
class PathSandbox:
    """把相对路径解析到 root 内，任何逃逸都抛 ``PolicyDenied``。"""

    root: Path
    allow_symlinks: bool = False
    max_bytes: int = 1_048_576

    def __post_init__(self) -> None:
        self.root = Path(self.root).expanduser().resolve()

    # ------------------------------------------------------------------
    def resolve(self, raw: str, *, must_exist: bool = True) -> Path:
        text = str(raw or "").strip()
        if not text:
            raise PolicyDenied("路径不能为空")
        if "\x00" in text:
            raise PolicyDenied("路径包含 NUL 字节")
        if _DRIVE_RELATIVE.match(text):
            raise PolicyDenied(f"拒绝盘符相对路径：{text}")
        if text.startswith("\\\\") or text.startswith("//"):
            raise PolicyDenied(f"拒绝 UNC 路径：{text}")
        if _ADS_RE.match(Path(text).name) and _is_windows():
            raise PolicyDenied(f"拒绝备用数据流写法：{text}")

        candidate = Path(text)
        if not candidate.is_absolute():
            candidate = self.root / candidate

        if not self.allow_symlinks:
            self._reject_symlink_parts(candidate)

        try:
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError) as exc:  # 循环链接等
            raise PolicyDenied(f"路径无法解析：{text}（{exc}）") from exc

        if not self._contains(resolved):
            raise PolicyDenied(
                f"路径越界：{text} 不在沙箱 {self.root} 内",
                details={"root": str(self.root), "resolved": str(resolved)},
            )

        name = resolved.name.split(".")[0].lower()
        if _is_windows() and name in _WINDOWS_RESERVED:
            raise PolicyDenied(f"拒绝 Windows 保留设备名：{resolved.name}")

        if must_exist and not resolved.exists():
            raise PolicyDenied(f"路径不存在：{text}")
        return resolved

    def _contains(self, path: Path) -> bool:
        try:
            path.relative_to(self.root)
        except ValueError:
            return False
        return True

    def _reject_symlink_parts(self, path: Path) -> None:
        """逐段检查符号链接，防止「root/link → 外部」这种解析后才发现太晚的情况。"""
        try:
            parts = path.parts
        except (TypeError, ValueError):  # pragma: no cover - 防御
            return
        current = Path(parts[0]) if parts else self.root
        for part in parts[1:]:
            current = current / part
            try:
                if current.is_symlink():
                    raise PolicyDenied(f"路径包含符号链接：{current}")
            except OSError:  # pragma: no cover - 无权限探测
                continue

    # ------------------------------------------------------------------
    def read_text(self, raw: str, encoding: str = "utf-8") -> str:
        path = self.resolve(raw)
        if not path.is_file():
            raise PolicyDenied(f"不是普通文件：{path.name}")
        size = path.stat().st_size
        if size > self.max_bytes:
            raise PolicyDenied(f"文件过大：{size} 字节，上限 {self.max_bytes}")
        data = path.read_bytes()
        if b"\x00" in data[:4096]:
            raise PolicyDenied("疑似二进制文件，拒绝作为文本读取")
        for candidate in (encoding, "utf-8", "gbk"):
            try:
                return data.decode(candidate)
            except (UnicodeDecodeError, LookupError):
                continue
        return data.decode("utf-8", errors="replace")


_ENV_KEEP = {
    "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC",
    "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LANG", "LC_ALL",
    "PYTHONPATH", "PYTHONIOENCODING", "PYTHONUTF8", "NUMBER_OF_PROCESSORS",
}
_SECRET_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH")


def scrub_env(extra: Optional[Dict[str, str]] = None, base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """只保留运行必需变量；任何名字带 KEY/TOKEN/SECRET 的一律丢弃。"""
    source = dict(base if base is not None else os.environ)
    cleaned: Dict[str, str] = {}
    for name, value in source.items():
        upper = name.upper()
        if upper not in _ENV_KEEP and not upper.startswith("LC_"):
            continue
        if any(hint in upper for hint in _SECRET_HINTS):
            continue
        cleaned[name] = value
    for name, value in (extra or {}).items():
        upper = str(name).upper()
        if any(hint in upper for hint in _SECRET_HINTS):
            continue
        cleaned[str(name)] = str(value)
    cleaned.setdefault("PYTHONIOENCODING", "utf-8")
    return cleaned


@dataclass
class SubprocessSandbox:
    root: Path
    timeout_s: float = 10.0
    network: bool = False
    max_output_chars: int = 20_000
    env: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.root = Path(self.root).expanduser().resolve()

    def build_env(self) -> Dict[str, str]:
        env = scrub_env(self.env)
        if not self.network:
            dead = "http://127.0.0.1:9"
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
                env[name] = dead
            env["NO_PROXY"] = ""
        return env

    def run(self, argv: Sequence[str], *, timeout_s: Optional[float] = None, stdin: str = "") -> Dict[str, str]:
        if isinstance(argv, (str, bytes)):
            raise PolicyDenied("argv 必须是列表；禁止传字符串以防 shell 注入")
        args = [str(item) for item in argv]
        if not args:
            raise PolicyDenied("argv 不能为空")
        limit = float(timeout_s if timeout_s is not None else self.timeout_s)
        try:
            completed = subprocess.run(
                args,
                cwd=str(self.root),
                env=self.build_env(),
                input=stdin,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=limit,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": "false",
                "error": f"子进程超时（{limit}s）",
                "stdout": "",
                "stderr": "",
            }
        except FileNotFoundError as exc:
            return {"ok": "false", "error": f"可执行文件不存在：{exc}", "stdout": "", "stderr": ""}
        except OSError as exc:
            return {"ok": "false", "error": f"子进程启动失败：{exc}", "stdout": "", "stderr": ""}
        return {
            "ok": "true" if completed.returncode == 0 else "false",
            "returncode": str(completed.returncode),
            "stdout": (completed.stdout or "")[: self.max_output_chars],
            "stderr": (completed.stderr or "")[: self.max_output_chars],
            "error": "" if completed.returncode == 0 else f"退出码 {completed.returncode}",
        }


def python_executable() -> str:
    return sys.executable or shutil.which("python") or "python"


__all__ = ["PathSandbox", "SubprocessSandbox", "python_executable", "scrub_env"]
