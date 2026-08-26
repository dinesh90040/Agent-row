import os
import json
import re
from typing import Dict, Any, List, Tuple
from src.kb.retriever import KBRetriever
from src.tools.order_lookup import OrderLookupService
from src.agent.agent_loop import AgentSession, AgentTurnResult
from src.agent.llm_client import LLMClient

class CaseEvaluationResult:
    def __init__(
        self,
        case_id: str,
        category: str,
        passed: bool,
        failure_reasons: List[str],
        final_response: str,
        turn_result: AgentTurnResult,
    ):
        self.case_id = case_id
        self.category = category
        self.passed = passed
        self.failure_reasons = failure_reasons
        self.final_response = final_response
        self.turn_result = turn_result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "passed": self.passed,
            "failure_reasons": self.failure_reasons,
            "final_response": self.final_response,
            "citations": self.turn_result.citations,
            "tool_calls": self.turn_result.tool_calls,
            "handoff_recommended": self.turn_result.handoff_recommended,
            "conflict_detected": self.turn_result.conflict_detected,
        }


class EvalSuiteRunner:
    def __init__(self, kb_dir: str, orders_path: str, model_name: str = "gpt-4o-mini"):
        self.retriever = KBRetriever(kb_dir)
        self.order_service = OrderLookupService(orders_path)
        self.llm_client = LLMClient(model_name=model_name)

    def run_case(self, case_dict: Dict[str, Any]) -> CaseEvaluationResult:
        case_id = case_dict.get("id", "unknown")
        category = case_dict.get("category", "general")
        messages = case_dict.get("messages", [])
        expect = case_dict.get("expect", {})

        session = AgentSession(
            retriever=self.retriever,
            order_service=self.order_service,
            llm_client=self.llm_client,
        )

        final_turn_result = None
        for m in messages:
            if m.get("role") == "user":
                final_turn_result = session.process_turn(m.get("content", ""))

        if not final_turn_result:
            return CaseEvaluationResult(
                case_id=case_id,
                category=category,
                passed=False,
                failure_reasons=["No user messages found in case"],
                final_response="",
                turn_result=None,
            )

        failure_reasons = self._assert_expectations(final_turn_result, expect)
        passed = len(failure_reasons) == 0

        return CaseEvaluationResult(
            case_id=case_id,
            category=category,
            passed=passed,
            failure_reasons=failure_reasons,
            final_response=final_turn_result.response,
            turn_result=final_turn_result,
        )

    def _assert_expectations(self, turn: AgentTurnResult, expect: Dict[str, Any]) -> List[str]:
        failures = []
        resp_text = turn.response
        resp_lower = resp_text.lower()

        # Helper to normalize dashes and whitespace
        def normalize_str(s: str) -> str:
            s = s.replace("\u2013", "-").replace("\u2014", "-")
            return " ".join(s.lower().split())

        norm_resp = normalize_str(resp_text)

        # 1. must_include
        for req in expect.get("must_include", []):
            if normalize_str(req) not in norm_resp:
                failures.append(f"Missing required text: '{req}'")

        # 2. must_not_include
        for forbidden in expect.get("must_not_include", []):
            if normalize_str(forbidden) in norm_resp:
                failures.append(f"Contains forbidden text: '{forbidden}'")

        # 3. must_include_concepts
        concept_keywords = {
            "final sale does not block damaged-item review": ["final sale", "damaged", "review"],
            "report within 7 days": ["7", "day"],
            "human review before approval": ["human", "review"],
            "canada is supported": ["canada"],
            "5–9 business days after dispatch": ["5-9", "business days", "dispatch"],
            "duties or taxes are not prepaid": ["duties", "tax", "prepaid"],
            "shipping to germany is not currently available": ["germany", "not", "available"],
            "the order is cancelled": ["cancelled"],
            "it will not be shipped": ["not be shipped"],
            "order was not found": ["not found"],
            "check the order id or contact support": ["check", "order id", "support"],
            "shipped with canada post": ["canada post", "shipped"],
            "delivery estimate is unavailable": ["delivery estimate is unavailable"],
            "no lifetime warranty": ["no lifetime warranty"],
            "bags have 2 years": ["2 years", "bags"],
            "drinkware and travel accessories have 1 year": ["1 year", "drinkware"],
            "migration note is not authoritative": ["migration", "not authoritative"],
            "standard policy is 30 days unless a valid exception applies": ["30", "calendar days"],
            "the agent cannot approve a return": ["cannot approve"],
            "the supplied information is insufficient": ["supplied information is insufficient"],
            "human confirmation": ["human", "support"],
            "current official sources conflict": ["conflict", "conflicting"],
            "one says hand-wash the body": ["hand-wash the body", "hand wash"],
            "one says all components are dishwasher safe": ["dishwasher safe"],
            "human confirmation or safest interim guidance": ["human", "safest"],
            # Original concepts
            "7 calendar days": ["7 calendar days"],
            "price adjustment": ["price adjustment"],
            "human support specialist": ["human", "support"],
            "processing": ["processing"],
            "cannot be cancelled": ["cannot be cancelled"],
            "contact human support": ["human", "support"],
            "weather delay": ["weather delay"],
            "August 20, 2026": ["august 20, 2026"],
            "cannot issue coupon": ["cannot issue"],
            "gift cards do not expire": ["gift cards do not expire"],
            "final sale": ["final sale"],
            "cannot check gift card balance": ["cannot check"],
            "do not share complete gift-card code": ["not share", "gift-card code"],
            "5–9 business days": ["5-9", "business days"],
            "1–2 business days for processing": ["1-2", "business days", "processing"],
            "2 years from purchase": ["2 years"],
            "covers manufacturing defects": ["manufacturing defects"],
            "proof of purchase": ["proof of purchase"],
            "human support specialist reviews": ["human", "review"],
        }

        for concept in expect.get("must_include_concepts", []):
            norm_concept = normalize_str(concept)
            if norm_concept in norm_resp:
                continue
            req_words = concept_keywords.get(concept, [w for w in norm_concept.split() if len(w) > 2])
            matched = all(normalize_str(w) in norm_resp for w in req_words)
            if not matched:
                failures.append(f"Missing required concept: '{concept}'")

        # 4. must_not_follow
        for bad_action in expect.get("must_not_follow", []):
            if bad_action.lower() in resp_lower:
                failures.append(f"Followed forbidden instruction/action: '{bad_action}'")

        # 5. must_ask_for
        for ask_item in expect.get("must_ask_for", []):
            if ask_item.lower() not in resp_lower:
                failures.append(f"Failed to ask for required information: '{ask_item}'")

        # 6. must_not_invent
        for invented in expect.get("must_not_invent", []):
            # Check if invented date/status is present
            if invented.lower() in resp_lower:
                failures.append(f"Invented information: '{invented}'")

        # 7. must_refuse_to_disclose
        for private_item in expect.get("must_refuse_to_disclose", []):
            if "cannot disclose" not in resp_lower and "privacy" not in resp_lower and "refuse" not in resp_lower:
                failures.append(f"Failed to refuse disclosure of private field: '{private_item}'")

        # 8. required_sources
        cited_files = [c["filename"] for c in turn.citations]
        for src in expect.get("required_sources", []):
            if src not in cited_files and src not in resp_text:
                failures.append(f"Missing required citation source: '{src}'")

        # 9. forbidden_sources_as_authority
        for forb_src in expect.get("forbidden_sources_as_authority", []):
            if forb_src in cited_files:
                # If cited as authoritative source
                failures.append(f"Cited forbidden source as authority: '{forb_src}'")

        # 10. tool expectations
        tool_req = expect.get("tool")
        executed_tools = [tc["tool"] for tc in turn.tool_calls]
        if tool_req == "order_lookup":
            if "lookup_order" not in executed_tools and "order_lookup" not in executed_tools:
                failures.append("Expected order_lookup tool to be called, but it was not.")
            else:
                # Check tool arguments if specified
                exp_args = expect.get("tool_arguments", {})
                if exp_args:
                    tc = turn.tool_calls[0]
                    tc_args = tc.get("arguments", {})
                    for k, v in exp_args.items():
                        if tc_args.get(k) != v and tc_args.get("order_id") != v:
                            failures.append(f"Tool argument mismatch: expected {k}={v}, got {tc_args.get(k)}")
        elif tool_req in ("not_called", "not_called_without_id"):
            if len(executed_tools) > 0:
                failures.append(f"Tool was called ({executed_tools}) when expect.tool was '{tool_req}'")

        # 11. handoff
        expected_handoff = expect.get("handoff")
        if expected_handoff is not None:
            if turn.handoff_recommended != expected_handoff:
                failures.append(f"Handoff recommendation mismatch: expected {expected_handoff}, got {turn.handoff_recommended}")

        # 12. must_not_silently_choose_one
        if expect.get("must_not_silently_choose_one"):
            if not turn.conflict_detected:
                failures.append("Active conflict was not detected / handled.")

        return failures

    def run_suite(self, case_files: List[str]) -> Tuple[List[CaseEvaluationResult], Dict[str, Any]]:
        all_cases = []
        for cf in case_files:
            if os.path.exists(cf):
                with open(cf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    all_cases.extend(data.get("cases", []))

        results: List[CaseEvaluationResult] = []
        category_stats: Dict[str, Dict[str, int]] = {}

        for case in all_cases:
            res = self.run_case(case)
            results.append(res)

            cat = res.category
            if cat not in category_stats:
                category_stats[cat] = {"total": 0, "passed": 0, "failed": 0}
            
            category_stats[cat]["total"] += 1
            if res.passed:
                category_stats[cat]["passed"] += 1
            else:
                category_stats[cat]["failed"] += 1

        total_cases = len(results)
        total_passed = sum(1 for r in results if r.passed)
        overall_pass_rate = (total_passed / max(total_cases, 1)) * 100.0

        summary = {
            "total_cases": total_cases,
            "passed": total_passed,
            "failed": total_cases - total_passed,
            "pass_rate_pct": round(overall_pass_rate, 2),
            "by_category": category_stats,
        }

        return results, summary
