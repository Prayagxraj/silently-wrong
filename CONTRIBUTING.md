# Add one case

Bring a small program that runs successfully yet violates a clearly stated goal. Use synthetic data, a deterministic CPU example and a public documentation link. Keep client data, API keys, external services, model downloads and network calls out of examples.

1. Copy a case in `cases/` to the next two-digit number and a short filename. Use NumPy or PyTorch.
2. Write a goal that makes the intended result unambiguous. Give three distinct choices. Include the actual output exactly once.
3. Put the original and corrected programs in the two zero-argument functions. Each should run on its own with only the module imports. Aim for at most ten short lines per snippet. Print one unambiguous result.
4. Set `observed` and `expected` to the exact strings printed by those functions. Avoid numerical near-ties that change across platforms. Round for display where appropriate.
5. Explain why the surprising output happens and name one test that would prevent a repeat. Link the closest primary reference.
6. Add a `VISUAL` dictionary in the same file. Give it a title and two entries, `original` and `corrected`. Each entry needs an `expression` using variables from the snippet, its `values` rounded to four decimals, and a short `note`. For boolean arrays use 1 and 0. Keep the visual small enough for a phone. The regression tests execute these expressions, so review them as code.
7. Run `python tools/build.py` to regenerate the Markdown index, in-repo quiz and offline HTML. Edit the template in `tools/play.html` for UI changes. Keep the displayed case count in the introduction and setup instructions current.
8. Read all changed code before running it. In a clean test environment, run `python -m unittest discover -s tests -v`, `python tools/build.py --check` and `python quiz.py --case NN`. Open the generated HTML, verify both tabs and check the exported puzzle on a narrow screen.

Include the goal, reproduction command, observed and corrected outputs, documentation link and dependency versions in your proposed change. Write original examples. Never copy a private incident or proprietary code.
