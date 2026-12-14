"""
Measures how well the confidence score separates questions the lectures cover from questions
they do not, and prints the accuracy for several thresholds.

    python calibrate_threshold.py

Questions live in data/lecture_calibration.json ("in_domain" / "out_of_domain"); edit them to
test your own lectures.  Pick the threshold with the best accuracy and set it in the app.
"""

import json
import numpy as np

from lecture_loader import load_materials
from lecture_search import LectureSearch


def auc(pos, neg):
    pos, neg = np.array(pos), np.array(neg)
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def main():
    chunks, errors = load_materials("materials")
    ls = LectureSearch(chunks)
    cal = json.load(open("data/lecture_calibration.json", encoding="utf-8"))
    pos = [ls.best_confidence(q) for q in cal["in_domain"]]
    neg = [ls.best_confidence(q) for q in cal["out_of_domain"]]
    print(f"{len(chunks)} lecture pages | {len(pos)} in-lecture questions | {len(neg)} out-of-lecture questions")
    print(f"AUC = {auc(pos, neg):.3f}  (1.0 = perfect separation)\n")
    print("threshold | accuracy | lecture questions sent to the web | other questions answered from lectures")
    for t in np.arange(0.20, 0.61, 0.05):
        missed = sum(1 for c in pos if c < t)
        false = sum(1 for c in neg if c >= t)
        acc = (len(pos) - missed + len(neg) - false) / (len(pos) + len(neg))
        print(f"  {t:.2f}    |  {acc:.3f}   |  {missed:2d} / {len(pos)}                           |  {false:2d} / {len(neg)}")


if __name__ == "__main__":
    main()
