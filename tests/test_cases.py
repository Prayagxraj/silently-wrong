"""Execute authored functions and the exact code visible to readers."""

import contextlib
import io
import json
import re
import runpy
from html import unescape
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from tools.build import collect, render
from tools.inspect_case import measure
from quiz import ask

ROOT = Path(__file__).resolve().parents[1]


def output(fn):
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture), warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fn()
    return capture.getvalue().strip()


class Cases(unittest.TestCase):
    def test_outputs(self):
        for entry in collect():
            path = ROOT / "cases" / entry["path"]
            ns = runpy.run_path(str(path))
            for fn, key in (("original", "observed"), ("corrected", "expected")):
                with self.subTest(file=path.name, version=fn):
                    self.assertEqual(output(ns[fn]), entry[key])

    def test_visible_snippets(self):
        for entry in collect():
            for fn, key in (("original", "observed"), ("corrected", "expected")):
                with self.subTest(file=entry["path"], version=fn):
                    code = compile(entry[fn], entry["path"], "exec")
                    self.assertEqual(output(lambda: exec(code, {})), entry[key])

    def test_visuals(self):
        for entry in collect():
            for kind in ("original", "corrected"):
                visual = entry["visual"][kind]
                with self.subTest(file=entry["path"], version=kind):
                    values = measure(entry[kind], visual["expression"])
                    self.assertEqual(values, visual["values"])
                    self.assertTrue(visual["note"])
                    if isinstance(values, list):
                        self.assertGreater(len(values), 0)
                        if isinstance(values[0], list):
                            self.assertTrue(all(len(row) == len(values[0]) for row in values))

    def test_quiz_grading(self):
        cases = collect()
        for i, case in enumerate(cases, 1):
            for key, answer in zip("abc", case["choices"]):
                with self.subTest(file=case["path"], key=key):
                    with patch(
                        "builtins.input", side_effect=["invalid", key]
                    ), contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(ask(case, i, len(cases)), answer == case["observed"])

    def test_github_and_browser(self):
        cases = collect()
        files = render()
        expected = [case[key] for case in cases for key in ("original", "corrected")]
        markdown = files["PLAY.md"]
        self.assertEqual(re.findall(r"```python\n(.*?)\n```", markdown, re.S), expected)
        embedded = re.search(
            r'<script id="data" type="application/json">(.*?)</script>', files["index.html"], re.S
        )
        self.assertEqual(json.loads(embedded.group(1)), cases)
        for i, case in enumerate(cases, 1):
            self.assertIn(f"## Case {i:02}\n", markdown)
            self.assertIn(f"(PLAY.md#case-{i:02})", files["README.md"])
            self.assertIn(f"(cases/{case['path']})", files["README.md"])
        self.assertEqual(markdown.count("<details>"), markdown.count("</details>"))

    def test_reading_mode(self):
        cases = collect()
        content = render()["index.html"].split('<main id="app">', 1)[1].split("</main>")[0]
        self.assertEqual(content.count("<article>"), len(cases))
        self.assertEqual(content.count("<summary>Reveal answer and fix</summary>"), len(cases))
        self.assertEqual(
            [unescape(result) for result in re.findall(r"<pre>(.*?)</pre>", content, re.S)],
            [case[key] for case in cases for key in ("original", "corrected")],
        )

    def test_artifacts(self):
        for file, fresh in render().items():
            self.assertEqual((ROOT / file).read_text(encoding="utf-8"), fresh)


if __name__ == "__main__":
    unittest.main()
