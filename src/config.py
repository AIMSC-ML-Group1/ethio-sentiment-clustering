"""Load project settings from ``config.yaml`` and read the YouTube API key.

Takes in : path to config.yaml (optional).
Returns  : a dictionary with all settings; paths are turned into absolute
           ``pathlib.Path`` objects and the folders are created.

The API key is NEVER stored in config.yaml or in the code. It is read from
Colab Secrets, or from an environment variable, or from a ``.env`` file.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# Project root = the folder that contains the ``src`` folder.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

API_KEY_NAME = "YOUTUBE_API_KEY"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Read config.yaml and return the settings as a dictionary.

    Args:
        config_path: Path to the YAML file. Default: ``<project root>/config.yaml``.

    Returns:
        Dictionary of settings. ``cfg["paths"]`` holds absolute Path objects.

    Raises:
        FileNotFoundError: the config file does not exist.
        ValueError: the file is empty or a required section is missing.
    """
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Config file is empty or not valid YAML: {path}")
    for section in ("project", "paths", "collection"):
        if section not in cfg:
            raise ValueError(f"Missing section '{section}' in {path}")

    # Make every path absolute and create the folders.
    root = path.resolve().parent
    resolved: dict[str, Path] = {}
    for key, value in cfg["paths"].items():
        p = Path(value)
        if not p.is_absolute():
            p = root / p
        # A path with a file ending (like .log) is a file: create its parent.
        folder = p.parent if p.suffix else p
        folder.mkdir(parents=True, exist_ok=True)
        resolved[key] = p
    cfg["paths"] = resolved
    cfg["project_root"] = root
    return cfg


def get_api_key(name: str = API_KEY_NAME) -> str:
    """Return the YouTube API key without ever writing it in the code.

    Search order:
        1. Google Colab Secrets (the key icon in the left bar of Colab).
        2. An environment variable with the same name.
        3. A ``.env`` file in the project root (line: ``YOUTUBE_API_KEY=...``).

    Raises:
        RuntimeError: the key was not found in any of the three places.
    """
    # 1. Colab Secrets (only works inside Google Colab).
    try:
        from google.colab import userdata  # type: ignore

        key = userdata.get(name)
        if key:
            return key.strip()
    except Exception:
        pass  # not in Colab, or the secret does not exist / is not shared

    # 2 + 3. Environment variable, after loading .env if it exists.
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass

    key = os.environ.get(name, "").strip()
    if key:
        return key

    raise RuntimeError(
        f"API key '{name}' not found. In Colab: open Secrets (key icon), add "
        f"'{name}', and turn on 'Notebook access'. On a laptop: copy "
        f".env.example to .env and put the key there."
    )
