import uuid
from typing import Dict, List, Optional
from src.kb.retriever import KBRetriever
from src.tools.order_lookup import OrderLookupService
from src.agent.llm_client import LLMClient
from src.agent.agent_loop import AgentSession, AgentTurnResult
from src.observability.logger import StructuredTurnLogger

class SessionManager:
    """Manages multi-turn conversation sessions isolated by session_id."""
    def __init__(
        self,
        retriever: KBRetriever,
        order_service: OrderLookupService,
        llm_client: Optional[LLMClient] = None,
        logger: Optional[StructuredTurnLogger] = None,
        max_history_turns: int = 6,
    ):
        self.retriever = retriever
        self.order_service = order_service
        self.llm_client = llm_client or LLMClient()
        self.logger = logger or StructuredTurnLogger()
        self.max_history_turns = max_history_turns
        self._sessions: Dict[str, AgentSession] = {}

    def get_or_create_session(self, session_id: Optional[str] = None) -> tuple[str, AgentSession]:
        """Retrieve existing session or instantiate a new isolated session."""
        if not session_id:
            session_id = f"sess_{uuid.uuid4().hex[:8]}"
        
        if session_id not in self._sessions:
            self._sessions[session_id] = AgentSession(
                retriever=self.retriever,
                order_service=self.order_service,
                llm_client=self.llm_client,
                max_history_turns=self.max_history_turns,
            )
        
        return session_id, self._sessions[session_id]

    def process_message(self, user_message: str, session_id: Optional[str] = None) -> tuple[str, AgentTurnResult]:
        """Route user message to the specified session and log turn trace."""
        sess_id, session = self.get_or_create_session(session_id)
        turn_result = session.process_turn(user_message)
        
        # Log structured turn
        if self.logger:
            self.logger.log_turn(sess_id, turn_result.trace)

        return sess_id, turn_result

    def update_llm_client(self, llm_client: LLMClient) -> None:
        """Update active LLM client across all managed sessions."""
        self.llm_client = llm_client
        for session in self._sessions.values():
            session.llm_client = llm_client

    def clear_session(self, session_id: str) -> bool:
        """Clear history for a specific session."""
        if session_id in self._sessions:
            self._sessions[session_id].reset()
            return True
        return False

    def list_sessions(self) -> List[str]:
        """List active session IDs."""
        return list(self._sessions.keys())

