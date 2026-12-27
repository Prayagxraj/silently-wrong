"""Play the quiz in a terminal. Only the Python standard library is needed."""

import argparse
from difflib import unified_diff

from tools.build import collect


def ask(case, i, total):
    print(f"\n[{i:02}/{total}] {case['title']} · {case['library']}")
    print(case["goal"], "\n")
    print(case["original"], "\n")
    print("    ".join(f"{k}) {v}" for k, v in zip("ABC", case["choices"])))
    while True:
        value = input("What prints? [A/B/C, Q to quit] ").strip().upper()
        if value == "Q":
            return None
        if value in ("A", "B", "C"):
            break
    correct = case["choices"]["ABC".index(value)] == case["observed"]
    print("\n" + ("Correct." if correct else "Look again."), "It prints", case["observed"])
    print(case["why"], "\n")
    changes = unified_diff(
        case["original"].splitlines(),
        case["corrected"].splitlines(),
        fromfile="original",
        tofile="corrected",
        lineterm="",
        n=1,
    )
    print("\n".join(changes))
    print("\nFixed output", case["expected"])
    print(case["guard"])
    print("Source", case["source"])
    return correct


def main():
    cases = collect()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=range(1, len(cases) + 1))
    args = parser.parse_args()
    score = answered = 0
    try:
        for i, case in enumerate(cases, 1):
            if args.case and args.case != i:
                continue
            outcome = ask(case, i, len(cases))
            if outcome is None:
                break
            answered += 1
            score += int(outcome)
    except (EOFError, KeyboardInterrupt):
        print()
    if answered:
        print(f"\nSilently Wrong · {score}/{answered} correct")


if __name__ == "__main__":
    main()
