import os
import re
import json
from typing import List, Dict, Any, Optional
from src.kb.retriever import KBRetriever, RetrievalResult, ConflictReport
from src.tools.order_lookup import OrderLookupService, LOOKUP_ORDER_TOOL_DEFINITION
from src.agent.prompts import SYSTEM_PROMPT, format_retrieved_docs_prompt
from src.agent.llm_client import LLMClient, LLMResponse

class AgentTurnResult:
    def __init__(
        self,
        response: str,
        citations: List[Dict[str, str]],
        tool_calls: List[Dict[str, Any]],
        retrieved_chunks: List[Dict[str, Any]],
        conflict_detected: bool,
        handoff_recommended: bool,
        trace: Dict[str, Any],
    ):
        self.response = response
        self.citations = citations
        self.tool_calls = tool_calls
        self.retrieved_chunks = retrieved_chunks
        self.conflict_detected = conflict_detected
        self.handoff_recommended = handoff_recommended
        self.trace = trace

    def to_dict(self) -> Dict[str, Any]:
        return {
            "response": self.response,
            "citations": self.citations,
            "tool_calls": self.tool_calls,
            "retrieved_chunks": self.retrieved_chunks,
            "conflict_detected": self.conflict_detected,
            "handoff_recommended": self.handoff_recommended,
            "trace": self.trace,
        }


class AgentSession:
    def __init__(
        self,
        retriever: KBRetriever,
        order_service: OrderLookupService,
        llm_client: Optional[LLMClient] = None,
        max_history_turns: int = 6,
    ):
        self.retriever = retriever
        self.order_service = order_service
        self.llm_client = llm_client or LLMClient()
        self.max_history_turns = max_history_turns
        self.history: List[Dict[str, str]] = []

    def reset(self):
        self.history.clear()

    def process_turn(self, user_message: str) -> AgentTurnResult:
        """
        Executes a single conversational turn:
        1. Contextualize query and retrieve KB chunks + conflict detection.
        2. Format prompt with system prompt, history, and retrieved docs.
        3. Model decides whether to answer or call lookup_order tool.
        4. Execute tool if requested and feed back tool_result.
        5. Generate final response, extract citations, determine handoff, and record trace.
        """
        # Step 1: Query retrieval (combining recent user context if follow-up)
        retrieval_query = user_message
        if len(self.history) >= 2:
            # If follow up query like "what about Canada?", combine previous user query
            prev_user_msgs = [m["content"] for m in self.history if m["role"] == "user"]
            if prev_user_msgs:
                retrieval_query = f"{prev_user_msgs[-1]} {user_message}"

        retrieved_results, conflict_report = self.retriever.retrieve(
            retrieval_query,
            top_k=4,
            allow_internal=False,
            allow_superseded=False,
        )

        retrieved_docs_text = format_retrieved_docs_prompt(retrieved_results, conflict_report)

        # Step 2: Assemble messages for LLM
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{retrieved_docs_text}"}
        ]

        # Append recent history
        for m in self.history[-self.max_history_turns:]:
            messages.append({"role": m["role"], "content": m["content"]})

        # Append current user message
        messages.append({"role": "user", "content": user_message})

        tools = [LOOKUP_ORDER_TOOL_DEFINITION]
        executed_tool_calls: List[Dict[str, Any]] = []

        # Step 3: First LLM call
        first_resp: LLMResponse = self.llm_client.chat_completion(messages, tools=tools)

        final_content = first_resp.content

        # Step 4: Handle tool calls if any
        if first_resp.tool_calls:
            for tc in first_resp.tool_calls:
                call_name = tc.get("name")
                call_args = tc.get("arguments", {})
                call_id = tc.get("id", "call_1")

                if call_name == "lookup_order":
                    order_id = call_args.get("order_id")
                    sanitized_result = self.order_service.lookup_order(order_id)
                    executed_tool_calls.append({
                        "tool": "lookup_order",
                        "arguments": call_args,
                        "result": sanitized_result
                    })

                    # Add assistant message with tool call and tool result message
                    messages.append({
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": call_name,
                                "arguments": json.dumps(call_args)
                            }
                        }]
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": call_name,
                        "content": json.dumps(sanitized_result)
                    })

            # Call LLM again to synthesize tool output into final response
            second_resp: LLMResponse = self.llm_client.chat_completion(messages, tools=tools)
            final_content = second_resp.content or ""

        if not final_content:
            final_content = "I apologize, but I could not process your request. Please contact human support."

        # Step 5: Extract citations and evaluate handoff recommendation
        citations = self._extract_citations(final_content, retrieved_results)
        handoff_recommended = self._detect_handoff(
            final_content,
            executed_tool_calls,
            conflict_report,
            retrieved_results,
            user_message
        )

        # Step 6: Update conversation history
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": final_content})

        # Step 7: Build structured turn trace (no secrets or raw PII)
        trace = {
            "user_message": user_message,
            "retrieval_query": retrieval_query,
            "retrieved_chunks": [r.to_dict() for r in retrieved_results],
            "conflict_report": conflict_report.to_dict(),
            "tool_calls": executed_tool_calls,
            "final_response": final_content,
            "citations": citations,
            "handoff_recommended": handoff_recommended,
        }

        return AgentTurnResult(
            response=final_content,
            citations=citations,
            tool_calls=executed_tool_calls,
            retrieved_chunks=[r.to_dict() for r in retrieved_results],
            conflict_detected=conflict_report.conflict_detected,
            handoff_recommended=handoff_recommended,
            trace=trace,
        )

    def _extract_citations(self, text: str, retrieved_results: List[RetrievalResult]) -> List[Dict[str, str]]:
        """Extract [filename.md > Heading] or filename citations from response text."""
        citations = []
        pattern = re.compile(r"\[([0-9A-Za-z_-]+\.md)(?:\s*>\s*([^\]]+))?\]")
        matches = pattern.findall(text)
        
        seen = set()
        for filename, heading in matches:
            key = (filename, heading.strip() if heading else "")
            if key not in seen:
                seen.add(key)
                citations.append({
                    "filename": filename,
                    "heading": heading.strip() if heading else ""
                })

        # Fallback: if explicit filename mentioned in text, include it
        for r in retrieved_results:
            fn = r.chunk.filename
            if fn in text and not any(c["filename"] == fn for c in citations):
                citations.append({
                    "filename": fn,
                    "heading": r.chunk.heading
                })

        return citations

    def _detect_handoff(
        self,
        response_text: str,
        tool_calls: List[Dict[str, Any]],
        conflict_report: ConflictReport,
        retrieved_results: List[RetrievalResult],
        user_message: str
    ) -> bool:
        """Determine if a human handoff or human support recommendation is present."""
        resp_lower = response_text.lower()
        q_lower = user_message.lower()

        # Explicit conflict detected triggers handoff
        if conflict_report.conflict_detected:
            return True

        # Tool result with exception or not found triggers handoff
        for tc in tool_calls:
            res = tc.get("result", {})
            if not res.get("found") or res.get("requires_human_support") or res.get("status") == "exception":
                return True

        # Handoff keywords in response
        handoff_phrases = [
            "human support",
            "human specialist",
            "support specialist",
            "contact our support",
            "contact support",
            "connect you with a human",
            "support team",
            "human agent",
            "human confirmation",
            "human review",
            "insufficient",
            "not have sufficient information",
        ]
        if any(phrase in resp_lower for phrase in handoff_phrases):
            return True

        return False
