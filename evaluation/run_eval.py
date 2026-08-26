import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import json
from src.kb.retriever import KBRetriever
from evaluation.eval_runner import EvalSuiteRunner
KB_DIR = os.path.join(BASE_DIR, "knowledge-base")
ORDERS_FILE = os.path.join(BASE_DIR, "data", "orders.json")
VISIBLE_CASES_FILE = os.path.join(BASE_DIR, "evaluation", "visible-cases.json")
ORIGINAL_CASES_FILE = os.path.join(BASE_DIR, "evaluation", "original-cases.json")

def main():
    print("=" * 80)
    print(" Aster & Row Support Agent — Evaluation Suite")
    print("=" * 80)

    runner = EvalSuiteRunner(KB_DIR, ORDERS_FILE)
    results, summary = runner.run_suite([VISIBLE_CASES_FILE, ORIGINAL_CASES_FILE])

    print("\n--- PER-CASE RESULTS ---")
    for r in results:
        status_str = "[PASS]" if r.passed else "[FAIL]"
        print(f"{status_str:<8} | ID: {r.case_id:<32} | Category: {r.category:<22}")
        if not r.passed:
            for f in r.failure_reasons:
                print(f"         +-- FAIL REASON: {f}")

    print("\n" + "=" * 80)
    print(" RESULTS BREAKDOWN BY CATEGORY")
    print("=" * 80)
    print(f"{'Category':<26} | {'Passed':<8} | {'Total':<8} | {'Pass Rate':<10}")
    print("-" * 80)
    for cat, stats in sorted(summary["by_category"].items()):
        pass_rate = (stats["passed"] / stats["total"]) * 100.0
        print(f"{cat:<26} | {stats['passed']:<8} | {stats['total']:<8} | {pass_rate:>6.1f}%")

    print("-" * 80)
    print(f"{'OVERALL TOTAL':<26} | {summary['passed']:<8} | {summary['total_cases']:<8} | {summary['pass_rate_pct']:>6.1f}%")
    print("=" * 80)

    # Save detailed JSON report
    report_path = os.path.join(BASE_DIR, "evaluation", "eval_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "summary": summary,
            "cases": [r.to_dict() for r in results]
        }, f, indent=2)
    print(f"\nDetailed eval report written to: {report_path}\n")

    if summary["failed"] > 0:
        sys.exit(1)
    sys.exit(0)

if __name__ == "__main__":
    main()
