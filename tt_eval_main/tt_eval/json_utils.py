from __future__ import annotations

import base64
import json
import re
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any


def now_run_name(prefix: str = "tt_eval") -> str:
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"


def slugify(text: str, max_len: int = 80) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")
    return slug[:max_len] or "run"


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = strip_json_fence(text)
    decoder = json.JSONDecoder()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = None
        for start in _find_positions(cleaned, "{"):
            try:
                candidate, _ = decoder.raw_decode(cleaned[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                parsed = candidate
                break
        if parsed is None:
            return {"raw_response": text}
    return parsed if isinstance(parsed, dict) else {"raw_response": text}


def parse_json_list(text: str) -> list[Any]:
    cleaned = strip_json_fence(text)
    decoder = json.JSONDecoder()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = None
        for start in _find_positions(cleaned, "["):
            try:
                candidate, _ = decoder.raw_decode(cleaned[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, list):
                parsed = candidate
                break
        if parsed is None:
            return []
    return parsed if isinstance(parsed, list) else []


def strip_json_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    return cleaned


def _find_positions(text: str, needle: str) -> list[int]:
    positions: list[int] = []
    start = text.find(needle)
    while start != -1:
        positions.append(start)
        start = text.find(needle, start + 1)
    return positions


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def write_image_from_b64(image_b64: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(base64.b64decode(image_b64))
    return output_path


def write_image_from_url(url: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        output_path.write_bytes(response.read())
    return output_path


def link_or_copy_file(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    try:
        dest.symlink_to(source.resolve())
    except OSError:
        shutil.copy2(source, dest)


def ensure_dir_symlink(target_dir: Path, symlink_root: Path, link_name: str) -> Path:
    symlink_root.mkdir(parents=True, exist_ok=True)
    link_path = symlink_root / slugify(link_name)
    if link_path.exists() or link_path.is_symlink():
        if link_path.is_symlink() or link_path.is_file():
            link_path.unlink()
        else:
            shutil.rmtree(link_path)
    try:
        link_path.symlink_to(target_dir.resolve(), target_is_directory=True)
    except OSError:
        shutil.copytree(target_dir, link_path)
    return link_path


def coerce_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if value is None:
        return []
    text = str(value).strip()
    return [text] if text else []


def coerce_score(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def coerce_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "yes", "y", "1", "satisfied", "stop"}:
        return True
    if text in {"false", "no", "n", "0", "unsatisfied", "continue"}:
        return False
    return default
