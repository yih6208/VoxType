"""Shared scoring for the cleanup case files (cleanup_cases.json, cleanup_heldout.json, ...).
   {"raw", "same": true}                        should keep: output equals raw after norm()
   {"raw", "must": [...], "mustnot": [...]}     should fix: every `must` and no `mustnot` substring in the output
   optional "must_any": [[a, b], [c, ...]]      ... and at least one string of every group
   optional "note"                              free text (why the case is labelled this way), ignored here"""
import re

norm = lambda s: re.sub(r"[\s，。、？！,.?!：:；;「」\"'-]", "", s).lower()


def is_keep(case: dict) -> bool:
    return bool(case.get("same"))


def passes(case: dict, out: str) -> bool:
    if is_keep(case):
        return norm(out) == norm(case["raw"])
    return (all(x in out for x in case.get("must", []))
            and all(any(x in out for x in group) for group in case.get("must_any", []))
            and not any(x in out for x in case.get("mustnot", [])))
