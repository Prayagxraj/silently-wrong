"""Build the offline game and Markdown index without importing any cases."""

import argparse
import ast
from html import escape
import json
import textwrap
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- cases:start -->"
END = "<!-- cases:end -->"


def collect():
    entries = []
    for number, path in enumerate(sorted((ROOT / "cases").glob("*.py")), 1):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        info = next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CASE"
        )
        visual = next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "VISUAL"
        )
        info["visual"] = visual
        if not path.name.startswith(f"{number:02d}_"):
            raise ValueError(f"Use consecutive two-digit case numbers. Check {path.name}")
        choices = info["choices"]
        if (
            len(choices) != 3
            or len(set(choices)) != 3
            or info["observed"] not in choices
            or info["observed"] == info["expected"]
        ):
            raise ValueError(f"Invalid quiz answers in {path.name}")
        link = urlsplit(info["source"])
        if link.scheme != "https" or not link.hostname:
            raise ValueError(f"Missing HTTPS reference in {path.name}")
        imports = [
            ast.get_source_segment(source, item)
            for item in tree.body
            if isinstance(item, (ast.Import, ast.ImportFrom))
        ]
        info["library"] = "NumPy" if "import numpy as np" in imports else "PyTorch"
        info["path"] = path.name
        lines = source.splitlines()
        for fn in ("original", "corrected"):
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn)
            block = textwrap.dedent("\n".join(lines[node.body[0].lineno - 1 : node.end_lineno]))
            info[fn] = "\n".join(imports) + "\n\n" + block
        entries.append(info)
    if not entries:
        raise ValueError("Missing case files")
    return entries


def playbook(entries):
    """Keep the complete challenge playable in the repository preview."""
    lines = [
        "# Silently Wrong",
        "",
        "Predict the output before opening each answer. Give yourself one point "
        "for every correct guess. [Browse the index](README.md#case-index).",
        "",
    ]
    for number, case in enumerate(entries, 1):
        choices = "　".join(f"**{key}** `{value}`" for key, value in zip("ABC", case["choices"]))
        letter = "ABC"[case["choices"].index(case["observed"])]
        onward = (
            f"[Next case →](#case-{number + 1:02})"
            if number < len(entries)
            else "[Finished! Return to the index](README.md#case-index)"
        )
        lines.extend(
            [
                f"## Case {number:02}",
                "",
                f"**{case['title']}** · {case['topic']}",
                "",
                case["goal"],
                "",
                "```python",
                case["original"],
                "```",
                "",
                choices,
                "",
                "<details>",
                "<summary>Reveal the answer and fix</summary>",
                "",
                f"**{letter}** · The original prints `{case['observed']}`.",
                "",
                case["why"],
                "",
                "```python",
                case["corrected"],
                "```",
                "",
                f"The corrected version prints `{case['expected']}`.",
                "",
                case["guard"],
                "",
                "<details><summary>Inspect the intermediate values</summary>",
                "",
                f"**{case['visual']['title']}**",
                "",
                *[
                    f"**{label}** · `{entry['values']}`  " + chr(10) + entry["note"] + chr(10)
                    for label, entry in (
                        ("Original", case["visual"]["original"]),
                        ("Fixed", case["visual"]["corrected"]),
                    )
                ],
                "</details>",
                "",
                f"[Runnable example](cases/{case['path']}) · "
                f"[{case['reference']}]({case['source']})",
                "",
                "</details>",
                "",
                onward,
                "",
            ]
        )
    return "\n".join(lines)


def reading(entries):
    """Leave a usable reading mode in HTML previews that block JavaScript."""
    cards = [
        '<section class="reading"><h1>Predict the output</h1>',
        '<p class="lede">Reading mode · Open in a browser for scoring and interactive examples.</p>',
    ]
    for number, case in enumerate(entries, 1):
        choices = " · ".join(f"{key}) {escape(val)}" for key, val in zip("ABC", case["choices"]))
        cards.append(
            f'<article><h2>{number:02} · {escape(case["title"])}</h2>'
            f'<p>{escape(case["goal"])}</p><pre>{escape(case["original"])}</pre>'
            f"<b>{choices}</b><details><summary>Reveal answer and fix</summary>"
            f'<p>The output is {escape(case["observed"])}. {escape(case["why"])}</p>'
            f'<pre>{escape(case["corrected"])}</pre><p>Fixed output · {escape(case["expected"])}</p>'
            "</details></article>"
        )
    return "".join(cards) + "</section>"


def render():
    entries = collect()
    data = json.dumps(entries, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (ROOT / "tools" / "play.html").read_text(encoding="utf-8")
    page = template.replace("__CASES__", data).replace("__READING__", reading(entries))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    rows = ["| # | Challenge | Area | Source | Reference |", "|---|---|---|---|---|"]
    for i, case in enumerate(entries, 1):
        rows.append(
            f"| {i:02} | [{case['title']}](PLAY.md#case-{i:02}) | "
            f"{case['topic']} | [{case['library']}](cases/{case['path']}) | "
            f"[{case['reference']}]({case['source']}) |"
        )
    if readme.count(START) != 1 or readme.count(END) != 1:
        raise ValueError("README needs a single pair of case index markers")
    index = (
        readme.split(START)[0]
        + START
        + "\n\n"
        + "\n".join(rows)
        + "\n\n"
        + END
        + readme.split(END)[1]
    )
    return {"index.html": page, "README.md": index, "PLAY.md": playbook(entries)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, content in render().items():
        target = ROOT / name
        if args.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != content:
                raise SystemExit(f"{name} is stale. Run python tools/build.py")
        else:
            target.write_text(content, encoding="utf-8")
    print("Checked" if args.check else "Built", len(collect()), "cases")
