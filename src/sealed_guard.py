"""Airtight Sealed-Set Interceptor & ReadReceipt Generator (P10 sealed_v7 compliance).

Enforces SEALED == 0 across every raw dataset read, cache build, and split generation.
Any attempted access to a sealed dataset, model class, physical unit, or archive member
immediately increments `sealed_hits` and raises `SealedAccessError`.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set


class SealedAccessError(RuntimeError):
    """Raised immediately whenever a sealed dataset/class/unit/file is touched."""


# Canonical P10 sealed_v7 exclusion sets (immutable)
SEALED_DATASET_TOKENS: frozenset[str] = frozenset({
    "uavsig",
})

SEALED_RFUAV_CLASSES: frozenset[str] = frozenset({
    "dautel evo nano",
    "autel_evo_nano",
    "autel evo nano",
    "dji mini3",
    "dji_mini_3",
    "dji_mini3",
    "djmini3",
    "djmini3.rar",
})

SEALED_DRFF_R2_UNITS: frozenset[str] = frozenset({
    "mavicair2_1",
    "mavicair2_8",
    "mavicair2s_1",
    "mavicair2s_4",
    "mini4pro_2",
})

SEALED_DRONERFB_DIR_UNITS: frozenset[str] = frozenset({
    "a2",
    "c2",
    "d1",
    "e1",
    "e2",
    "e3",
})

SEALED_HOVERING_UNITS: frozenset[str] = frozenset({
    "uav4",
})

SEALED_DRONEMMSET_UNITS: frozenset[str] = frozenset({
    "t0010",
})

# Compiled boundary regexes for path-level defense-in-depth
_R2_SEALED_RE = re.compile(
    r"(?:^|[^a-z0-9])(mavicair2_1|mavicair2_8|mavicair2s_1|mavicair2s_4|mini4pro_2)(?:[^0-9]|$)",
    re.IGNORECASE,
)
_DIR_SEALED_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:dir_)?(a2|c2|d1|e1|e2|e3)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_HOV_SEALED_RE = re.compile(r"(?:^|[^a-z0-9])(uav4)(?:[^0-9]|$)", re.IGNORECASE)
_DMM_SEALED_RE = re.compile(r"(?:^|[^a-z0-9])(t0010)(?:[^0-9]|$)", re.IGNORECASE)


def _norm(s: Optional[str]) -> str:
    return "" if s is None else str(s).strip().lower().replace("\\", "/")


def is_sealed_violation(
    path: Optional[str] = None,
    dataset: Optional[str] = None,
    unit: Optional[str] = None,
    model: Optional[str] = None,
    member: Optional[str] = None,
) -> Optional[str]:
    """Return a human-readable violation reason if sealed, else None."""
    p_norm = _norm(path)
    ds_norm = _norm(dataset)
    u_norm = _norm(unit)
    m_norm = _norm(model)
    mem_norm = _norm(member)
    joined = " | ".join(x for x in (p_norm, ds_norm, u_norm, m_norm, mem_norm) if x)

    # 1. UAVSig: entire dataset sealed
    for tok in SEALED_DATASET_TOKENS:
        if tok in joined:
            return f"SEALED_DATASET:{tok}"

    # 2. RFUAV sealed classes
    for cls_tok in SEALED_RFUAV_CLASSES:
        if cls_tok in joined:
            return f"SEALED_RFUAV_CLASS:{cls_tok}"

    # 3. DRFF-R2 sealed 5 physical units (apply globally on unit/path/member;
    #    note DRFF-R1 uses snake_case `mavic_air2_1` which is a distinct dataset!)
    is_r1 = ("drff-r1" in ds_norm) or ("drff_r1" in ds_norm) or ("drff-r1" in p_norm) or ("drff_r1" in p_norm)
    if not is_r1:
        u_clean = u_norm.removeprefix("r2_")
        if u_clean in SEALED_DRFF_R2_UNITS:
            return f"SEALED_DRFF_R2_UNIT:{unit}"
        if _R2_SEALED_RE.search(p_norm) or _R2_SEALED_RE.search(mem_norm):
            return f"SEALED_DRFF_R2_PATH:{path or member}"

    # 4. DroneRFb-DIR sealed 6 physical units (A2/C2/D1/E1/E2/E3)
    is_dir = any(k in (ds_norm + " " + p_norm) for k in ("dronerfb", "twin_dronerf", "uva_rff", "dir_"))
    if is_dir or u_norm.startswith("dir_"):
        u_dir = u_norm.removeprefix("dir_")
        if u_dir in SEALED_DRONERFB_DIR_UNITS:
            return f"SEALED_DRONERFB_DIR_UNIT:{unit}"
        # Check basename/member token (never match parent folder drive letters like D:/)
        base_name = os.path.basename(p_norm) if p_norm else ""
        if base_name and _DIR_SEALED_RE.search(base_name):
            return f"SEALED_DRONERFB_DIR_FILE:{base_name}"
        if mem_norm and _DIR_SEALED_RE.search(mem_norm):
            return f"SEALED_DRONERFB_DIR_MEMBER:{member}"

    # 5. Hovering-UAV uav4
    is_hov = "hovering" in (ds_norm + " " + p_norm)
    if is_hov:
        if u_norm in SEALED_HOVERING_UNITS or _HOV_SEALED_RE.search(p_norm) or _HOV_SEALED_RE.search(mem_norm):
            return f"SEALED_HOVERING_UNIT:{unit or path or member}"

    # 6. DroneMMset T0010
    if u_norm in SEALED_DRONEMMSET_UNITS or _DMM_SEALED_RE.search(p_norm) or _DMM_SEALED_RE.search(mem_norm):
        return f"SEALED_DRONEMMSET_UNIT:{unit or path or member}"

    # 7. WiSig ManyTx pickle without explicit non-sealed handling is forbidden in Paper 2
    if "manytx.pkl" in p_norm or "manytx.zip" in p_norm:
        return f"SEALED_WISIG_MANYTX_FORBIDDEN_IN_PAPER2:{path}"

    return None


@dataclass
class ReadReceipt:
    """Audit trail of all dataset reads with hard SEALED == 0 assertion."""

    task_name: str
    policy_version: str = "P10_sealed_v7_paper2"
    created_utc: str = field(
        default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).isoformat()
    )
    allowed_entries: List[Dict[str, str]] = field(default_factory=list)
    sealed_hits: int = 0
    blocked_attempts: List[Dict[str, str]] = field(default_factory=list)
    datasets_touched: Set[str] = field(default_factory=set)
    units_touched: Set[str] = field(default_factory=set)

    def to_dict(self) -> Dict[str, object]:
        payload = {
            "task_name": self.task_name,
            "policy_version": self.policy_version,
            "created_utc": self.created_utc,
            "sealed_hits": self.sealed_hits,
            "allowed_count": len(self.allowed_entries),
            "datasets_touched": sorted(self.datasets_touched),
            "units_touched": sorted(self.units_touched),
            "blocked_attempts": self.blocked_attempts,
            "allowed_entries": self.allowed_entries,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
        return payload

    def save(self, out_path: str | Path) -> Path:
        assert self.sealed_hits == 0, (
            f"HARD ASSERTION FAILED: sealed_hits={self.sealed_hits} != 0! "
            f"Blocked attempts: {self.blocked_attempts}"
        )
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return out_p


class SealedGuard:
    """Gatekeeper that MUST wrap every raw file/member access in Paper 2."""

    def __init__(self, task_name: str = "paper2_orthohier") -> None:
        self.receipt = ReadReceipt(task_name=task_name)

    @property
    def sealed_hits(self) -> int:
        return self.receipt.sealed_hits

    def check_and_log(
        self,
        path: Optional[str | Path] = None,
        dataset: str = "",
        unit: Optional[str] = None,
        model: Optional[str] = None,
        member: Optional[str] = None,
    ) -> None:
        path_str = str(path) if path is not None else ""
        reason = is_sealed_violation(
            path=path_str,
            dataset=dataset,
            unit=unit,
            model=model,
            member=member,
        )
        if reason is not None:
            self.receipt.sealed_hits += 1
            self.receipt.blocked_attempts.append(
                {
                    "reason": reason,
                    "dataset": dataset,
                    "unit": str(unit or ""),
                    "model": str(model or ""),
                    "path": path_str,
                    "member": str(member or ""),
                }
            )
            raise SealedAccessError(
                f"[SEALED_GUARD BLOCKED] {reason} | dataset={dataset}, unit={unit}, "
                f"model={model}, path={path_str}, member={member}"
            )

        if dataset:
            self.receipt.datasets_touched.add(dataset)
        if unit:
            self.receipt.units_touched.add(f"{dataset}:{unit}" if dataset else str(unit))
        self.receipt.allowed_entries.append(
            {
                "dataset": dataset,
                "unit": str(unit or ""),
                "model": str(model or ""),
                "path": path_str,
                "member": str(member or ""),
            }
        )

    def check_units_clean(self, dataset: str, units: Iterable[str]) -> None:
        for u in units:
            reason = is_sealed_violation(dataset=dataset, unit=u)
            if reason is not None:
                self.receipt.sealed_hits += 1
                raise SealedAccessError(f"[SEALED_GUARD UNIT CHECK] {reason} ({dataset}:{u})")

    def assert_clean(self) -> None:
        assert self.receipt.sealed_hits == 0, (
            f"SEALED == 0 violated! sealed_hits={self.receipt.sealed_hits}"
        )

    def write_receipt(self, out_path: str | Path) -> Path:
        return self.receipt.save(out_path)
