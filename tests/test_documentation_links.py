"""Check repository links used by the README, guides and verification notes."""

import os
import re
from pathlib import Path
from posixpath import normpath
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r'\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+"[^"]*")?\s*\)')
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
SKIP = {"local", "build", "output", "outputs", "tests", "tmp", "temp"}


def _documents():
    yield ROOT / "README.md"
    yield ROOT / "README.en.md"
    for directory in ("docs", "figures", "verification"):
        for folder, dirs, files in os.walk(ROOT / directory):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP]
            for name in sorted(files):
                if name.endswith(".md") and not name.startswith("."):
                    yield Path(folder) / name


def _parse(text):
    """Extract inline destinations and GitHub-style ATX heading fragments."""
    links, anchors = [], set()
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        if fence:
            tail = line.strip()
            if tail.startswith(fence) and not tail.strip(fence[0]):
                fence = None
            continue
        if match := FENCE.match(line):
            fence = match[1]
            continue
        if line.startswith(("    ", "\t")):
            continue
        if match := HEADING.match(line):
            title = LINK.sub("]", match[1]).lower()
            title = re.sub(r"\s+#+$", "", title)
            slug = re.sub(r"[^\w -]", "", title).replace(" ", "-")
            anchor = slug
            count = 0
            while anchor in anchors:
                count += 1
                anchor = f"{slug}-{count}"
            anchors.add(anchor)
        prose = re.sub(r"(`+).*?\1", "", line)
        for first, second in LINK.findall(prose):
            link = first or second
            url = urlsplit(link)
            if not url.scheme and not url.netloc and not url.path.startswith("/"):
                links.append((number, link))
    return links, anchors


def _check_target(source, link, docs):
    url = urlsplit(link)
    relative = source.relative_to(ROOT)
    if url.path:
        relative = relative.parent / unquote(url.path)
    name = normpath(relative.as_posix())
    target = (ROOT / name).resolve()
    if not target.is_relative_to(ROOT) or not target.exists():
        return "missing or outside repository"
    if target.relative_to(ROOT).as_posix() != name:
        return "path case differs from repository"
    fragment = unquote(url.fragment)
    if not fragment:
        return None
    if target.suffix == ".md":
        if target not in docs or fragment not in docs[target][1]:
            return "missing Markdown heading"
    elif target.is_file() and (lines := re.fullmatch(r"L(\d+)(?:-L(\d+))?", fragment)):
        first, last = lines.groups()
        with target.open("rb") as f:
            if not 1 <= int(first) <= int(last or first) <= sum(1 for _ in f):
                return "invalid source line range"
    return None


def test_documentation_links():
    docs = {p: _parse(p.read_text(encoding="utf-8")) for p in _documents()}
    errors = []
    for source, (links, _) in docs.items():
        for line, link in links:
            if reason := _check_target(source, link, docs):
                errors.append(
                    f"{source.relative_to(ROOT).as_posix()}:{line}  {link} ({reason})"
                )
    assert not errors, "\n".join(errors)


def test_link_parser_skips_examples():
    links, headings = _parse(
        "## RGB-D 采集\n"
        "~~~sh\n# comment\n[example](absent.md)\n~~~\n"
        "`[inline](absent.md)` and [web](https://example.org)\n"
        "[top](#rgb-d-采集) [details](../README.md)\n"
    )
    assert links == [(7, "#rgb-d-采集"), (7, "../README.md")]
    assert headings == {"rgb-d-采集"}


def test_guides_are_reachable_from_the_project_readme():
    """An existing but unlinked guide is difficult to discover from a checkout."""
    docs = set(_documents())
    pending = [ROOT / "README.md"]
    seen = set()
    while pending:
        source = pending.pop()
        if source in seen:
            continue
        seen.add(source)
        links, _ = _parse(source.read_text(encoding="utf-8"))
        for _, link in links:
            target = (source.parent / unquote(urlsplit(link).path)).resolve()
            if target in docs:
                pending.append(target)
    assert not docs - seen, sorted(str(p.relative_to(ROOT)) for p in docs - seen)


def test_embedded_flowchart_matches_editable_source():
    for lang in ("", "-en"):
        diagram = ROOT / "figures" / ("revemap-pipeline" + lang)
        source = diagram.with_suffix(".mmd").read_text(encoding="utf-8").strip()
        page = diagram.with_suffix(".md").read_text(encoding="utf-8")
        assert source and f"```mermaid\n{source}\n```" in page


def test_public_command_index():
    from revemap.cli import build_parser

    text = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    summary = text.split("## 命令行速查", 1)[1].split("\n## ", 1)[0]
    documented = {
        name
        for row in summary.splitlines()
        if row.startswith("|")
        for name in re.findall(r"`([a-z0-9-]+)`", row)
    }
    # The mutually exclusive public choices appear as one group in --help.
    choices = re.search(r"\{([a-z0-9,-]+)\}", build_parser().format_usage())
    assert choices
    assert documented == set(choices[1].split(","))
