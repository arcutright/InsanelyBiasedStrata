#!/usr/bin/env python3
"""Build bench prompt files from self-contained HumanEval-style problems.

The problems are original (same flavor as HumanEval: short pure-Python specs with doctest
examples, no external resources, no network, no files) so the prompt corpus is reproducible.
Each run writes the same bytes.  Token counts are approximate (~4 chars/token for a BPE
tokenizer); the bench cells are named by their target token count and the server tokenizes
whatever text arrives.

    python make_prompts.py                # -> prompt-4k.txt, prompt-32k.txt beside this file
    python make_prompts.py --out-dir DIR  # somewhere else
"""
import argparse
from pathlib import Path

CHARS_PER_TOKEN = 4          # rough BPE average for English+code text
CELLS = {"4k": 4000, "32k": 32000}

HEADER = ("You are a senior Python engineer. For each numbered problem below, write a correct, "
          "idiomatic CPython solution that uses only the standard library, and add brief inline "
          "comments explaining the trickier lines. Work through every problem in order.\n\n")

PROBLEMS = [
    ("below_zero",
     'Implement below_zero(operations: list[int]) -> bool. You start with a balance of 0 and '
     'apply each +/- operation. Return True if the balance ever drops below 0, else False.\n'
     '    >>> below_zero([1, 2, 3])\n    False\n    >>> below_zero([1, 2, -4, 5])\n    True'),
    ("intersperse",
     'Implement intersperse(numbers: list[int], delimeter: int) -> list[int]. Insert delimeter '
     'between every pair of consecutive elements (not before the first or after the last).\n'
     '    >>> intersperse([], 4)\n    []\n    >>> intersperse([1, 2, 3], 4)\n    [1, 4, 2, 4, 3]'),
    ("rolling_max",
     'Implement rolling_max(numbers: list[int]) -> list[int]. At each index, return the largest '
     'element seen from the start up to and including that index.\n'
     '    >>> rolling_max([1, 2, 3, 2, 3])\n    [1, 2, 3, 3, 3]'),
    ("parse_nested",
     'Implement parse_nested(s: str) -> list[int]. Every group of balanced parentheses describes '
     'its nesting depth. Return the depths of all groups that contain at least one value, in '
     'order. Ignore spaces.\n'
     '    >>> parse_nested("(()) ((()))")\n    [2, 3]'),
    ("mean_absolute_deviation",
     'Implement mean_absolute_deviation(numbers: list[float]) -> float. The mean of the absolute '
     'differences of each element from the mean of the list.\n'
     '    >>> mean_absolute_deviation([1.0, 2.0, 3.0])\n    0.6666666666666666'),
    ("separate_paren_groups",
     'Implement separate_paren_groups(paren_string: str) -> list[str]. Split a string of several '
     'balanced groups into individual groups; groups are not nested inside each other.\n'
     '    >>> separate_paren_groups("( ) (( )) (( )( ))")\n    ["()", "(())", "(()())"]'),
    ("truncate",
     'Implement truncate(number: str) -> int. The argument is a float in decimal notation; '
     'return its integer part (floor toward zero).\n'
     '    >>> truncate("3.7")\n    3\n    >>> truncate("-3.7")\n    -3'),
    ("sum_product",
     'Implement sum_product(numbers: list[int]) -> tuple[int, int]. Return (sum, product) of the '
     'list, the product of an empty list being 1.\n'
     '    >>> sum_product([])\n    (0, 1)\n    >>> sum_product([1, 2, 3, 4])\n    (10, 24)'),
    ("monotonic",
     'Implement monotonic(l: list[int]) -> bool. True when the list is entirely non-increasing '
     'or entirely non-decreasing (duplicates allowed on one side only).\n'
     '    >>> monotonic([1, 2, 4, 20])\n    True\n    >>> monotonic([1, 4, 1, 20])\n    False'),
    ("smallest_change",
     'Implement smallest_change(arr: list[int]) -> int. The minimum number of elements to change '
     'so the list reads the same forwards and backwards.\n'
     '    >>> smallest_change([1, 2, 3])\n    1\n    >>> smallest_change([1, 2, 2])\n    1'),
    ("check_dict_case",
     'Implement check_dict_case(dct: dict) -> bool. True when every key is a string and they are '
     'all lower case or all upper case; False for an empty dict or a non-string key.\n'
     '    >>> check_dict_case({"a": "apple", "b": "banana"})\n    True\n'
     '    >>> check_dict_case({"a": "apple", "B": "banana"})\n    False'),
    ("prod_signs",
     'Implement prod_signs(numbers: list[int]) -> int | None. Return None when the list has a '
     'zero; otherwise the product of the signs (-1, 0, or 1) multiplied by the sum of the '
     'absolute values.\n'
     '    >>> prod_signs([1, 2, 3])\n    6\n    >>> prod_signs([1, -2, 3])\n    -6\n'
     '    >>> prod_signs([1, 0, 3])\n    None'),
    ("compare_one",
     'Implement compare_one(a: str | int | float, b: str | int | float) -> str | int | float. '
     'Return the larger value in its original type; when equal, return None.\n'
     '    >>> compare_one(1, "2")\n    "2"\n    >>> compare_one(1.0, 1.0)\n    None'),
    ("max_fill",
     'Implement max_fill(ball: list[int], capacity: int, operations: list[int]) -> int. The index '
     'of the first operation that makes some ball overflow its capacity, or -1 if none does.\n'
     '    >>> max_fill([1, 3], 5, [1, 2])\n    -1\n    >>> max_fill([1, 3], 5, [1, 5])\n    1'),
    ("count_upper",
     'Implement count_upper(s: str) -> int. Count vowels (a, e, i, o, u) whose position in the '
     'string is a multiple of 3.\n'
     '    >>> count_upper("aba")\n    1'),
    ("strlen",
     'Implement strlen(s: str) -> int. Count the characters whose ASCII code is even.\n'
     '    >>> strlen("abcd")\n    2'),
    ("add_elements",
     'Implement add_elements(lst: list[int]) -> int. Sum the elements at positions that are '
     'divisible by 3 but not by 7.\n'
     '    >>> add_elements([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])\n    10'),
    ("by_length",
     'Implement by_length(numbers: list[int]) -> list[str]. Sort descending, then replace the '
     'smallest with "One", the next with "Two" ... up to "Nine" (the largest keeps its number as '
     'a string); inputs outside 1..9 are untouched numbers in string form.\n'
     '    >>> by_length([2, 1, 1, 4, 5, 8, 2, 3])\n    ["Eight", "Five", "Four", "Three", "Two", '
     '"Two", "One", "One"]'),
    ("sort_array",
     'Implement sort_array(arr: list[int]) -> list[int]. Sort the odd values ascending, leaving '
     'every even value at its original index.\n'
     '    >>> sort_array([1, 5, 3])\n    [1, 3, 5]\n    >>> sort_array([5, 6, 3, 4])\n    [3, 6, 5, 4]'),
    ("make_palindrome",
     'Implement make_palindrome(string: str) -> str. Append the fewest characters to the end so '
     'the result reads the same forwards and backwards.\n'
     '    >>> make_palindrome("a")\n    "a"\n    >>> make_palindrome("abcd")\n    "abcdcba"'),
]


def build_cell(n_tokens: int) -> str:
    target_chars = n_tokens * CHARS_PER_TOKEN
    parts, i, size = [], 0, len(HEADER)
    while size < target_chars:
        name, spec = PROBLEMS[i % len(PROBLEMS)]
        block = "Problem %d. %s\n\n    def %s(): ...\n\n    %s\n\n" % (i + 1, name, name, spec)
        parts.append(block)
        size += len(block)
        i += 1
    # No final slice: the loop stops as soon as the target is reached, so the
    # last problem block stays intact (output may exceed target by <1 block).
    return HEADER + "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for cell, n in CELLS.items():
        text = build_cell(n)
        (out / ("prompt-%s.txt" % cell)).write_text(text, encoding="utf-8")
        print("prompt-%s.txt: %d chars, ~%d tokens" % (cell, len(text), len(text) // CHARS_PER_TOKEN))


if __name__ == "__main__":
    main()
