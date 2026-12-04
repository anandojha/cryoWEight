"""Read and write per-system configurations in XML or JSON."""

import ast
import json
from pathlib import Path
from xml.etree import ElementTree
from xml.sax.saxutils import escape

ROOT_TAG = "cryoweight"


def is_experimental_cfg(raw) -> bool:
    """Return True when a configuration dictionary selects experimental CryoJAX scoring."""
    if not isinstance(raw, dict):
        return False
    if "cryojax" in raw:
        return True
    rc = raw.get("reweight_config") or raw.get("reweight") or {}
    fam = str(raw.get("likelihood") or rc.get("likelihood") or "").strip().lower()
    return fam in ("experimental_cryoem", "real_cryoem", "cryojax")


def resolve_path(root, raw) -> str:
    """Resolve a path relative to root when not already absolute."""
    p = Path(raw)
    return str(p if p.is_absolute() else (Path(root) / p).resolve())


def _from_element(el):
    children = list(el)
    if children:
        return {child.tag: _from_element(child) for child in children}
    kind = el.get("type", "str")
    text = el.text if el.text is not None else ""
    if kind == "str":
        return text
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return text.strip().lower() == "true"
    if kind == "null":
        return None
    if kind == "dict":
        return {}
    if kind == "list":
        return ast.literal_eval(text)
    raise ValueError(f"unknown type attribute {kind!r} on <{el.tag}>")


def read_xml(path):
    """Read a config.xml into a nested Python dictionary."""
    root = ElementTree.parse(path).getroot()
    if root.tag != ROOT_TAG:
        raise ValueError(f"{path}: expected root <{ROOT_TAG}>, found <{root.tag}>")
    return {child.tag: _from_element(child) for child in root}


def _scalar(key, value):
    if value is None:
        return f'<{key} type="null" />'
    if value is True or value is False:
        return f'<{key} type="bool">{"true" if value else "false"}</{key}>'
    if isinstance(value, int):
        return f'<{key} type="int">{value}</{key}>'
    if isinstance(value, float):
        return f'<{key} type="float">{value!r}</{key}>'
    if isinstance(value, (list, tuple)):
        return f'<{key} type="list">{escape(repr(list(value)))}</{key}>'
    if isinstance(value, str):
        return f"<{key}>{escape(value)}</{key}>"
    raise TypeError(f"{key}: cannot store a {type(value).__name__} in config.xml")


def _lines(cfg, indent):
    pad = "  " * indent
    out = []
    for key, value in cfg.items():
        if isinstance(value, dict):
            if not value:
                out.append(f'{pad}<{key} type="dict" />')
            else:
                out.append(f"{pad}<{key}>")
                out.extend(_lines(value, indent + 1))
                out.append(f"{pad}</{key}>")
        else:
            out.append(pad + _scalar(key, value))
    return out


def write_xml(path, cfg):
    """Write a nested configuration dictionary to config.xml."""
    lines = _lines(cfg, 1)
    if lines:
        body = "\n".join(lines)
        text = f'<?xml version="1.0"?>\n<{ROOT_TAG}>\n{body}\n</{ROOT_TAG}>\n'
    else:
        text = f'<?xml version="1.0"?>\n<{ROOT_TAG}>\n</{ROOT_TAG}>\n'
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def read_json(path):
    """Read a config.json into a nested Python dictionary."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected top-level JSON object")
    return data


def write_json(path, cfg):
    """Write a nested configuration dictionary to config.json."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)
        handle.write("\n")


def read_config(path):
    """Read a system configuration from either .xml or .json."""
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return read_json(path)
    if suffix == ".xml":
        return read_xml(path)
    raise ValueError(f"Unsupported config format {suffix!r} for {path} (expected .xml or .json)")


def write_config(path, cfg):
    """Write a system configuration to either .xml or .json."""
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        write_json(path, cfg)
    elif suffix == ".xml":
        write_xml(path, cfg)
    else:
        raise ValueError(f"Unsupported config format {suffix!r} for {path} (expected .xml or .json)")
