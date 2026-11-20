# iot_docs — the generated documentation site

This directory is the MkDocs source. It contains **no hand-written pages**: `generate.py` builds
the whole site from the repository's Markdown and Python docstrings on every build.

## Build

```bash
uv pip install --python .venv/bin/python -r requirements-docs.txt   # or: pip install mkdocs
mkdocs serve          # http://127.0.0.1:8000
mkdocs build          # writes iot_site/
```

`mkdocs.yml` points `docs_dir` at this directory and `site_dir` at `iot_site/`. Both generated
trees are git-ignored.

## What is automatic

- **Pages.** `generate.py` walks the source Markdown (contract, overview, reports, studies, notes,
  benchmarks, figures, support) and writes `iot_docs/content/` with stable paths:
  - `content/00_contract.md`, `content/10_overview.md`;
  - `content/20_reports/…`, `content/30_studies/…`, `content/40_notes/…`;
  - `content/50_benchmarks/…`, `content/55_harness.md`, `content/60_figures/…`;
  - `content/api/<NN>_<subpackage>.md`.
  Relative Markdown links are rewritten to the generated page; the source path is appended at the
  bottom of every page.
- **Navigation.** MkDocs builds it from the file tree; numeric prefixes fix the section order and
  the H1 is the nav title. There is no nav list to maintain.
- **API.** `ast` reads every module under `src/iot/**` (no import, so optional dependencies cannot
  break the build), renders the module/class/function docstrings and the signatures.
- **Language.** Docstrings written in the house style (`CN:` first/second, `EN:` first) are split
  into two blocks. A fixed EN / 中文 switch in the top-right toggles them and remembers the choice
  in `localStorage`; `?lang=zh` also works. Authored Markdown that exists only in English is shown
  unchanged in both modes.
  To give a Markdown page two languages, wrap the sections yourself:

  ```markdown
  <div class="lang lang-en" markdown="1">

  English text.

  </div>

  <div class="lang lang-zh" markdown="1">

  中文文本。

  </div>
  ```

  The generator leaves those blocks intact and the same switch hides the other language.

The MkDocs hook (`hooks.py`) calls `generate.build()` in `on_pre_build`, so `mkdocs serve` rebuilds
the pages when a source file changes. Running `python iot_docs/generate.py` alone regenerates
`iot_docs/content/` without starting a server.

## Adding or changing a page

Edit the source file; never edit `iot_docs/content/` (it is deleted and rebuilt).

- A new study: add `studies/<axis>/<study>/README.md`; it appears under **Studies** automatically.
- A new report: add it under `iot_experiments/reports/current/`; it appears under **Reports**.
- A new module: add `src/iot/<package>/<module>.py`; its docstrings appear in the matching API page.
- A new section: add a root to `_pages()` in `generate.py` and a numeric prefix in the slug.

## Notes

- The repository's `docs/` belongs to HELLO-OT and is read-only under `AGENTS.md` §0; this site
  deliberately lives in `iot_docs/`.
- `mkdocs` is the only hard dependency (`requirements-docs.txt`). The generator itself uses only
  the standard library, so it cannot break on a missing optional package.
- If a docstring has only one language, that text is shown in both modes rather than a blank half.
