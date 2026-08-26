import os
import pytest
from evaluation.eval_runner import EvalSuiteRunner

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KB_DIR = os.path.join(BASE_DIR, "knowledge-base")
ORDERS_FILE = os.path.join(BASE_DIR, "data", "orders.json")
VISIBLE_CASES_FILE = os.path.join(BASE_DIR, "evaluation", "visible-cases.json")
ORIGINAL_CASES_FILE = os.path.join(BASE_DIR, "evaluation", "original-cases.json")

def test_full_evaluation_suite():
    runner = EvalSuiteRunner(KB_DIR, ORDERS_FILE)
    results, summary = runner.run_suite([VISIBLE_CASES_FILE, ORIGINAL_CASES_FILE])
    
    assert summary["total_cases"] == 21, f"Expected 21 cases (15 visible + 6 original), found {summary['total_cases']}"
    assert summary["failed"] == 0, f"{summary['failed']} eval cases failed:\n" + "\n".join(
        [f"{r.case_id}: {r.failure_reasons}" for r in results if not r.passed]
    )
