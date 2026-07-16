from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - exercised in bundled runtime
    yaml = None


def _expand_env_in_str(value: str) -> str:
    return os.path.expandvars(value)


def _strip_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    out = []
    for ch in line:
        if ch == "\\" and in_double and not escaped:
            escaped = True
            out.append(ch)
            continue
        if ch == "'" and not in_double and not escaped:
            in_single = not in_single
        elif ch == '"' and not in_single and not escaped:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            break
        out.append(ch)
        escaped = False
    return "".join(out).rstrip()


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none", "~"}:
        return None
    try:
        if any(ch in value for ch in ".eE"):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _load_simple_yaml(text: str, path: Path) -> dict[str, Any]:
    """Parse the project's simple mapping-only YAML configs without PyYAML."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = _strip_inline_comment(raw)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, sep, value = line.strip().partition(":")
        if sep != ":" or not key:
            raise ValueError(f"Unsupported YAML syntax in {path}:{lineno}: {raw}")
        while indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        value = value.strip()
        if value:
            parent[key] = _parse_scalar(value)
        else:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
    return root


def load_yaml_config(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(text)
    else:
        data = _load_simple_yaml(text, path)
    if not isinstance(data, dict):
        msg = f"Config {path} must be a mapping at the top level."
        raise ValueError(msg)
    return data


def resolve_data_root(cfg: dict[str, Any], config_path: Path) -> Path:
    """Resolve dataset root: MSLOC_DATA_ROOT env > config `data_root` > config file parent."""
    env = os.environ.get("MSLOC_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    dr = cfg.get("data_root")
    if dr:
        p = Path(_expand_env_in_str(str(dr))).expanduser()
        if not p.is_absolute():
            p = (config_path.parent / p).resolve()
        return p.resolve()
    return config_path.parent.resolve()


def resolve_path(data_root: Path, rel: str) -> Path:
    rel = _expand_env_in_str(rel.strip())
    p = Path(rel)
    if p.is_absolute():
        return p.resolve()
    return (data_root / p).resolve()
