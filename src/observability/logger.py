import os
import json
import time
import logging
from typing import Dict, Any, Optional

FORBIDDEN_LOG_PATTERNS = [
    "api_key",
    "password",
    "secret",
    "risk_score",
    "warehouse_note",
    "support_tags",
    "shipping_address",
]

class StructuredTurnLogger:
    """Structured JSON logger capturing all turn stages with strict PII and secret redaction."""
    def __init__(self, log_dir: Optional[str] = None):
        self.log_dir = log_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "logs"
        )
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_file = os.path.join(self.log_dir, "agent_traces.jsonl")

    def _sanitize_log_data(self, obj: Any) -> Any:
        """Recursively sanitizes dictionary or list data before logging."""
        if isinstance(obj, dict):
            sanitized = {}
            for k, v in obj.items():
                # Check for sensitive key names
                if any(p in k.lower() for p in FORBIDDEN_LOG_PATTERNS):
                    sanitized[k] = "[REDACTED]"
                elif k == "email" or "email" in k.lower():
                    sanitized[k] = "[REDACTED_EMAIL]"
                else:
                    sanitized[k] = self._sanitize_log_data(v)
            return sanitized
        elif isinstance(obj, list):
            return [self._sanitize_log_data(item) for item in obj]
        elif isinstance(obj, str):
            # Check for email pattern
            if "@" in obj and ("example.test" in obj or ".com" in obj or ".net" in obj):
                return "[REDACTED_EMAIL]"
            return obj
        return obj

    def log_turn(self, session_id: str, turn_trace: Dict[str, Any]):
        """Logs a single conversational turn as a JSON line."""
        timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        sanitized_trace = self._sanitize_log_data(turn_trace)

        log_entry = {
            "timestamp": timestamp,
            "session_id": session_id,
            "trace": sanitized_trace,
        }

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")

    def format_debug_summary(self, session_id: str, turn_trace: Dict[str, Any]) -> str:
        """Formats a human-readable debug summary of a turn for CLI or inspection."""
        lines = [
            f"[DEBUG TRACE] Session: {session_id}",
            f"  User Message: '{turn_trace.get('user_message')}'",
            f"  Retrieval Query: '{turn_trace.get('retrieval_query')}'",
            f"  Retrieved Chunks: {len(turn_trace.get('retrieved_chunks', []))}",
        ]
        for c in turn_trace.get("retrieved_chunks", []):
            lines.append(f"    - {c.get('filename')} > {c.get('heading')} (Score: {c.get('score')}, Boosted: {c.get('boosted_score')})")

        conflict = turn_trace.get("conflict_report", {})
        if conflict.get("conflict_detected"):
            lines.append(f"  [CONFLICT DETECTED]: {conflict.get('topic')} between {conflict.get('conflicting_sources')}")

        tool_calls = turn_trace.get("tool_calls", [])
        lines.append(f"  Tool Calls: {len(tool_calls)}")
        for tc in tool_calls:
            lines.append(f"    - Tool: {tc.get('tool')} | Args: {tc.get('arguments')} | Found: {tc.get('result', {}).get('found')}")

        lines.append(f"  Handoff Recommended: {turn_trace.get('handoff_recommended')}")
        citation_strs = [f"{c.get('filename')} > {c.get('heading')}" for c in turn_trace.get('citations', [])]
        lines.append(f"  Citations: {citation_strs}")
        return "\n".join(lines)
