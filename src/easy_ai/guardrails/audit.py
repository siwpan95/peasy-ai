"""审计日志：追加写 + 哈希链，能证明「没被改过」而不只是「写了日志」。

每条记录包含 ``prev``（上一条的哈希）与 ``hash``（本条内容 + prev 的 sha256）。
校验时从头重算，一旦某条被改或删，后续全部对不上，``verify`` 会指出断点。

不做的事：不签名（没有密钥管理就不假装防篡改），不轮转（轮转会断链，
需要时按日期分文件、各自成链）。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

GENESIS = "0" * 64


def _canonical(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass
class AuditRecord:
    seq: int
    ts: str
    event: str
    fields: Dict[str, Any]
    prev: str
    hash: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "ts": self.ts,
            "event": self.event,
            "fields": dict(self.fields),
            "prev": self.prev,
            "hash": self.hash,
        }


class AuditLog:
    name = "audit"

    def __init__(self, path: str | Path, *, enabled: bool = True, fsync: bool = False) -> None:
        self.path = Path(path).expanduser()
        self.enabled = bool(enabled)
        self.fsync = bool(fsync)
        self._lock = threading.Lock()
        self._seq = 0
        self._last_hash = GENESIS
        if self.enabled:
            self._recover()

    # ------------------------------------------------------------------
    def _recover(self) -> None:
        """从已有文件恢复 seq 与链尾，保证进程重启后链仍然连得上。"""
        if not self.path.is_file():
            return
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            self._seq = max(self._seq, int(record.get("seq", 0)))
            self._last_hash = str(record.get("hash") or self._last_hash)

    # ------------------------------------------------------------------
    def _digest(self, body: Dict[str, Any]) -> str:
        material = _canonical(body) + "|" + str(body.get("prev", GENESIS))
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def append(self, event: str, **fields: Any) -> Optional[AuditRecord]:
        if not self.enabled:
            return None
        with self._lock:
            self._seq += 1
            body = {
                "seq": self._seq,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "event": str(event),
                "fields": dict(fields),
                "prev": self._last_hash,
            }
            digest = self._digest(body)
            record = AuditRecord(
                seq=body["seq"], ts=body["ts"], event=body["event"], fields=body["fields"],
                prev=body["prev"], hash=digest,
            )
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
                    if self.fsync:
                        handle.flush()
                        os.fsync(handle.fileno())
            except OSError:
                return None
            self._last_hash = digest
            return record

    # ------------------------------------------------------------------
    def verify(self) -> Dict[str, Any]:
        if not self.path.is_file():
            return {"ok": True, "count": 0, "broken_at": None, "reason": "empty"}
        prev = GENESIS
        count = 0
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            count += 1
            try:
                record = json.loads(line)
            except ValueError:
                return {"ok": False, "count": count, "broken_at": count, "reason": "unparsable"}
            body = {
                "seq": record.get("seq"),
                "ts": record.get("ts"),
                "event": record.get("event"),
                "fields": record.get("fields") or {},
                "prev": record.get("prev"),
            }
            if record.get("prev") != prev:
                return {"ok": False, "count": count, "broken_at": count, "reason": "prev_mismatch"}
            if self._digest(body) != record.get("hash"):
                return {"ok": False, "count": count, "broken_at": count, "reason": "hash_mismatch"}
            prev = record.get("hash")
        return {"ok": True, "count": count, "broken_at": None, "reason": "ok"}

    def tail(self, limit: int = 10) -> List[Dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows = [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
        try:
            rows = [row for row in rows if isinstance(row, dict)]
        except TypeError:  # pragma: no cover
            return []
        return rows[-max(1, int(limit)) :]

    def describe(self) -> Dict[str, Any]:
        return {"path": str(self.path), "enabled": self.enabled, "seq": self._seq}


__all__ = ["AuditLog", "AuditRecord", "GENESIS"]
