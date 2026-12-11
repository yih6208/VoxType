Dictionaries/*.txt: OpenCC 1.4.2 (https://github.com/BYVoid/OpenCC, Apache License 2.0), exported from the
`.ocd2` files of the Python `opencc` 1.4.2 package with
`opencc_dict -i X.ocd2 -o X.txt -f ocd2 -t text`. OpenCC.swift reimplements the s2twp / t2s configurations of that
release (normalization, max-match segmentation, union / short-circuit dictionary groups).
Parity: Experiments/eval/opencc_parity.py (0 differences on 40,791 texts / 1.3 M characters).
