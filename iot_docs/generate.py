"""Generate the MkDocs source tree from the repository's Markdown and docstrings.

CN: 该脚本是文档站点的唯一生成器。它不手写任何页面：
    * 已有的 Markdown（AGENTS、reports、studies、notes、benchmarks、figures）被复制到
      `iot_docs/content/`，相对链接被改写成站点内链接；
    * `src/iot/**` 的模块/类/函数通过 AST 读取 docstring，生成 API 页面；
    * docstring 中的 `CN:` / `EN:` 段落被包进 `<div class="lang ...">`，由前端切换。
EN: This is the only generator for the site. It writes no page by hand:
    * existing Markdown is copied to `iot_docs/content/` with relative links rewritten;
    * `src/iot/**` modules, classes and functions are read with `ast` and rendered as API pages;
    * `CN:` / `EN:` blocks in docstrings become `<div class="lang ...">`, toggled in the browser.

Run it through the MkDocs hook (`mkdocs build` / `mkdocs serve`); it is also runnable directly:

    python iot_docs/generate.py

The generated tree is git-ignored; the source of truth remains the repository's own Markdown and
Python docstrings.
"""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(__file__).resolve().parent
CONTENT = DOCS / "content"


@dataclass(frozen=True)
class Page:
    source: Path
    slug: str


# ---------------------------------------------------------------------------
# Source discovery
# ---------------------------------------------------------------------------

REPORT_ORDER = {
    "README.md": "00_index.md",
    "STATE.md": "01_state.md",
    "EXPERIMENTS.md": "02_experiments.md",
    "INVENTORY.md": "03_inventory.md",
    "CHANGELOG.md": "04_changelog.md",
    "GLOSSARY.md": "05_glossary.md",
}


def _pages() -> list[Page]:
    pages: list[Page] = []
    add = pages.append

    fixed = [
        ("AGENTS.md", "content/00_contract.md"),
        ("iot_experiments/README.md", "content/10_overview.md"),
        ("iot_experiments/scripts/README.md", "content/70_scripts.md"),
        ("iot_experiments/harness/README.md", "content/55_harness.md"),
        ("data/README.md", "content/80_support/data.md"),
        ("cache/README.md", "content/80_support/cache.md"),
    ]
    for source, slug in fixed:
        if (ROOT / source).is_file():
            add(Page(ROOT / source, slug))

    reports = ROOT / "iot_experiments" / "reports"
    for path in sorted(reports.rglob("*.md")):
        if "legacy" in path.parts:
            continue
        rel = path.relative_to(reports)
        if len(rel.parts) == 1:
            name = REPORT_ORDER.get(rel.name, rel.name)
        else:
            name = str(rel).replace(os.sep, "/").replace("README.md", "00_index.md")
        add(Page(path, f"content/20_reports/{name}"))

    studies = ROOT / "iot_experiments" / "studies"
    for path in sorted(studies.rglob("README.md")):
        rel = path.relative_to(studies)
        if rel.name != "README.md" or len(rel.parts) < 2:
            continue
        slug = rel.parent.as_posix()
        add(Page(path, f"content/30_studies/{slug}.md"))

    for path in sorted((ROOT / "iot_experiments" / "notes").glob("*.md")):
        add(Page(path, f"content/40_notes/{path.name}"))

    benchmarks = ROOT / "iot_experiments" / "benchmarks"
    for name, slug in (("README.md", "00_index.md"), ("PROTOCOL.md", "01_protocol.md")):
        path = benchmarks / name
        if path.is_file():
            add(Page(path, f"content/50_benchmarks/{slug}"))

    figures = ROOT / "iot_experiments" / "figures"
    for name, slug in (("README.md", "00_index.md"), ("FIGURE_STYLE.md", "01_style.md")):
        path = figures / name
        if path.is_file():
            add(Page(path, f"content/60_figures/{slug}"))
    for path in sorted((figures / "metadata").glob("*.caption.md")):
        add(Page(path, f"content/60_figures/captions/{path.name}"))

    return pages


# ---------------------------------------------------------------------------
# Link rewriting
# ---------------------------------------------------------------------------

LINK_RE = re.compile(r"\]\(([^)\s]+)(\s+\"[^\"]*\")?\)")


def _rewrite_links(text: str, source: Path, target_slugs: dict[Path, str], slug: str) -> str:
    def replace(match: re.Match[str]) -> str:
        target, title = match.group(1), match.group(2) or ""
        if target.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        path_part, _, anchor = target.partition("#")
        if not path_part:
            return match.group(0)
        resolved = (source.parent / path_part).resolve()
        if resolved.is_dir():
            resolved = resolved / "README.md"
        resolved = resolved.resolve()
        new_slug = target_slugs.get(resolved)
        if new_slug is None:
            return match.group(0)
        relative = os.path.relpath(new_slug, start=os.path.dirname(slug) or ".")
        suffix = f"#{anchor}" if anchor else ""
        return f"]({relative}{suffix}{title})"

    return LINK_RE.sub(replace, text)


def _page_text(page: Page, target_slugs: dict[Path, str]) -> str:
    text = page.source.read_text(encoding="utf-8")
    text = _rewrite_links(text, page.source, target_slugs, page.slug)
    relative = page.source.relative_to(ROOT).as_posix()
    return text.rstrip() + f"\n\n---\n\n*Source: `{relative}`*\n"


# ---------------------------------------------------------------------------
# API pages from docstrings
# ---------------------------------------------------------------------------

LANG_MARK = re.compile(r"(?<![\w])(CN|EN):[ \t]*")


def _clean_doc(text: str | None) -> str:
    """Normalise a docstring without turning indented prose into code blocks."""
    if not text:
        return ""
    lines = text.expandtabs().splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return ""
    rest = [line for line in lines[1:] if line.strip()]
    if rest:
        indent = min(len(line) - len(line.lstrip()) for line in rest)
        lines = [lines[0]] + [line[indent:] if line.strip() else "" for line in lines[1:]]
    return "\n".join(line.rstrip() for line in lines).strip()


def _split_doc(text: str) -> tuple[str, str]:
    """Return (EN, CN) from a bilingual docstring.

    CN: 没有标记的 docstring 在两种语言下都显示；只有一种语言时两边都回退到它。
    EN: An unmarked docstring is shown in both languages; a single-language one is used for both.
    """
    if not text:
        return "", ""
    matches = list(LANG_MARK.finditer(text))
    if not matches:
        return text.strip(), text.strip()
    prefix = _clean_doc(text[: matches[0].start()])
    blocks: dict[str, list[str]] = {"EN": [], "CN": []}
    for index, match in enumerate(matches):
        language = match.group(1)
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        block = _clean_doc(text[match.end() : end])
        if block:
            blocks[language].append(block)
    en = "\n\n".join(blocks["EN"]).strip()
    cn = "\n\n".join(blocks["CN"]).strip()
    if prefix:
        en = f"{prefix}\n\n{en}".strip()
        cn = f"{prefix}\n\n{cn}".strip()
    if not en:
        en = cn
    if not cn:
        cn = en
    return en, cn


def _lang_blocks(text: str) -> str:
    en, cn = _split_doc(text)
    if not en and not cn:
        return ""
    return (
        '<div class="lang lang-en" markdown="1">\n\n'
        f"{en}\n\n</div>\n\n"
        '<div class="lang lang-zh" markdown="1">\n\n'
        f"{cn}\n\n</div>\n"
    )


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = ast.unparse(node.args)
    if args == "self":
        args = ""
    elif args.startswith("self, "):
        args = args[len("self, ") :]
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    result = f"{prefix} {node.name}({args})"
    if node.returns is not None:
        result += f" -> {ast.unparse(node.returns)}"
    return result


def _decorators(node: ast.AST) -> str:
    decorators = getattr(node, "decorator_list", [])
    if not decorators:
        return ""
    return "".join(f"@{ast.unparse(item)}\n" for item in decorators)


def _render_function(node: ast.FunctionDef | ast.AsyncFunctionDef, level: str) -> str:
    doc = _clean_doc(ast.get_docstring(node, clean=False))
    if not doc:
        return ""
    parts = [f"{level} `{_signature(node)}`", ""]
    parts.append("```python")
    parts.append(_decorators(node) + _signature(node))
    parts.append("```")
    parts.append("")
    parts.append(_lang_blocks(doc))
    parts.append("")
    return "\n".join(parts)


def _render_class(node: ast.ClassDef, level: str) -> str:
    doc = _clean_doc(ast.get_docstring(node, clean=False))
    bases = ", ".join(ast.unparse(base) for base in node.bases)
    header = f"class {node.name}" + (f"({bases})" if bases else "")
    parts = [f"{level} `{header}`", "", "```python", header, "```", ""]
    if doc:
        parts += [_lang_blocks(doc), ""]
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if item.name.startswith("_") and item.name != "__init__":
                continue
            rendered = _render_function(item, level + "#")
            if rendered:
                parts.append(rendered)
    return "\n".join(parts)


def _render_module(path: Path) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    module_name = ".".join(path.relative_to(ROOT / "src").with_suffix("").parts)
    parts = [f"## `{module_name}`", ""]
    module_doc = _clean_doc(ast.get_docstring(tree, clean=False))
    if module_doc:
        parts += [_lang_blocks(module_doc), ""]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            parts.append(_render_class(node, "###"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_"):
                continue
            parts.append(_render_function(node, "###"))
    return "\n".join(parts).strip()


SUBPACKAGE_ORDER = [
    "core",
    "exact",
    "relaxed",
    "entropic",
    "backends",
    "alternatives",
    "eval",
    "generators",
    "hierarchical",
    "external",
]


def _api_pages() -> dict[Path, str]:
    generated: dict[Path, str] = {}
    src = ROOT / "src" / "iot"
    packages = sorted(
        (path for path in src.iterdir() if path.is_dir() and path.name != "__pycache__"),
        key=lambda path: (
            SUBPACKAGE_ORDER.index(path.name) if path.name in SUBPACKAGE_ORDER else 99,
            path.name,
        ),
    )
    for index, package in enumerate(packages):
        lines = [f"# `iot.{package.name}`", ""]
        init = package / "__init__.py"
        if init.is_file():
            doc = _clean_doc(ast.get_docstring(ast.parse(init.read_text(encoding="utf-8")), clean=False))
            if doc:
                lines += [_lang_blocks(doc), ""]
        for module in sorted(package.glob("*.py")):
            if module.name == "__init__.py":
                continue
            lines.append(_render_module(module))
            lines.append("")
        destination = CONTENT / "api" / f"{index:02d}_{package.name}.md"
        generated[destination] = "\n".join(lines).rstrip() + "\n"
    return generated


# ---------------------------------------------------------------------------
# Landing page
# ---------------------------------------------------------------------------


def _index_text() -> str:
    body = """# fast-iot documentation

Generated from the repository's Markdown and Python docstrings. Nothing on this site is edited
by hand: change the source file and rebuild.

## Language

Use the **EN / 中文** switch in the top-right corner. Docstrings written with `CN:` / `EN:`
blocks show the selected language; pages that exist in only one language are shown as-is.

## Start here

- [The contract](content/00_contract.md) — `AGENTS.md`
- [Experiment overview and study ↔ report map](content/10_overview.md)
- [Reports index](content/20_reports/00_index.md)
- [Durable state](content/20_reports/01_state.md)
- [Glossary and notation](content/20_reports/05_glossary.md)
- [API reference](content/api/00_core.md)

## Sections

| section | contents |
| --- | --- |
| Reports | current results, EOT, components, superseded (historical) |
| Studies | one README per study: question, entry points, run command, report link |
| Notes | ideas and plans; never citable as results |
| Benchmarks | the frozen cross-method contract |
| Figures | style contract and per-figure captions |
| API | `iot.core`, `iot.exact`, `iot.relaxed`, `iot.entropic`, `iot.backends`, … |
| Support | data and cache notes |
"""
    return body


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _sync(generated: dict[Path, str]) -> None:
    """Write only changed files, so `mkdocs serve` does not loop on its own output."""
    CONTENT.mkdir(parents=True, exist_ok=True)
    for path, text in generated.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")

    for path in sorted(CONTENT.rglob("*"), reverse=True):
        if path.is_file() and path not in generated:
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def build() -> None:
    pages = _pages()
    target_slugs = {page.source.resolve(): page.slug for page in pages}
    generated = {DOCS / page.slug: _page_text(page, target_slugs) for page in pages}
    generated.update(_api_pages())
    generated[DOCS / "index.md"] = _index_text()
    _sync(generated)


if __name__ == "__main__":
    build()
    print(f"generated {CONTENT} and {DOCS / 'index.md'}")
