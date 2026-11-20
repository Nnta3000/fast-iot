"""MkDocs hook: rebuild the generated content before every build/serve.

CN: 页面全部来自仓库现有的 Markdown 和 docstring；`iot_docs/content/` 只是构建产物。
EN: All pages come from the repository's Markdown and docstrings; `iot_docs/content/` is a build
artefact.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate  # noqa: E402


def on_pre_build(config, **kwargs) -> None:  # type: ignore[no-untyped-def]
    """Regenerate content before MkDocs collects the docs tree."""
    generate.build()
