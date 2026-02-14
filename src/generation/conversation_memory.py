"""
Conversation Memory Module for Multi-Turn Context.
Stores and retrieves conversation history for follow-up questions.
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path

from ..config import settings


@dataclass
class ConversationTurn:
    """Single conversation turn (Q&A pair)."""
    query: str
    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    feedback: Optional[int] = None  # 1 = positive, 0 = negative, None = no feedback
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "sources": self.sources,
            "timestamp": self.timestamp.isoformat(),
            "feedback": self.feedback,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationTurn":
        return cls(
            query=data["query"],
            answer=data["answer"],
            sources=data.get("sources", []),
            timestamp=datetime.fromisoformat(data["timestamp"]) if data.get("timestamp") else datetime.now(),
            feedback=data.get("feedback"),
        )


class ConversationMemory:
    """
    Manages conversation history for multi-turn context.
    
    Features:
    - Stores last N conversation turns
    - Provides context for follow-up questions
    - Session-based isolation
    - Optional persistence
    """
    
    def __init__(
        self,
        max_turns: int = None,
        max_context_tokens: int = None,
        persist_path: Optional[str] = None,
    ):
        self.max_turns = max_turns or settings.max_conversation_turns
        self.max_context_tokens = max_context_tokens or settings.conversation_context_tokens
        self.persist_path = persist_path
        
        # Session-based conversation storage
        self._sessions: Dict[str, List[ConversationTurn]] = {}
    
    def add_turn(
        self,
        session_id: str,
        query: str,
        answer: str,
        sources: List[Dict[str, Any]] = None,
    ) -> None:
        """Add a new conversation turn."""
        if session_id not in self._sessions:
            self._sessions[session_id] = []
        
        turn = ConversationTurn(
            query=query,
            answer=answer,
            sources=sources or [],
        )
        
        self._sessions[session_id].append(turn)
        
        # Keep only last N turns
        if len(self._sessions[session_id]) > self.max_turns:
            self._sessions[session_id] = self._sessions[session_id][-self.max_turns:]
        
        # Persist if enabled
        if self.persist_path:
            self._save_session(session_id)
    
    def get_context(
        self,
        session_id: str,
        include_sources: bool = False,
    ) -> str:
        """Get formatted conversation context for LLM prompt."""
        if session_id not in self._sessions:
            return ""
        
        turns = self._sessions[session_id]
        if not turns:
            return ""
        
        context_parts = []
        total_chars = 0
        max_chars = self.max_context_tokens * 4  # Approximate chars per token
        
        # Build context from most recent turns (reverse order for recency bias)
        for turn in reversed(turns[:-1]):  # Exclude current turn
            turn_text = f"User: {turn.query}\nAssistant: {turn.answer}"
            
            if total_chars + len(turn_text) > max_chars:
                break
            
            context_parts.insert(0, turn_text)
            total_chars += len(turn_text)
        
        if not context_parts:
            return ""
        
        return "## Previous Conversation\n" + "\n\n".join(context_parts)
    
    def get_last_turn(self, session_id: str) -> Optional[ConversationTurn]:
        """Get the last conversation turn for a session."""
        if session_id not in self._sessions or not self._sessions[session_id]:
            return None
        return self._sessions[session_id][-1]
    
    def get_history(self, session_id: str) -> List[ConversationTurn]:
        """Get full conversation history for a session."""
        return self._sessions.get(session_id, [])
    
    def add_feedback(self, session_id: str, turn_index: int, feedback: int) -> bool:
        """Add feedback to a specific conversation turn."""
        if session_id not in self._sessions:
            return False
        
        turns = self._sessions[session_id]
        if turn_index < 0 or turn_index >= len(turns):
            return False
        
        turns[turn_index].feedback = feedback
        
        if self.persist_path:
            self._save_session(session_id)
        
        return True
    
    def clear_session(self, session_id: str) -> None:
        """Clear conversation history for a session."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            
            if self.persist_path:
                session_file = Path(self.persist_path) / f"{session_id}.json"
                if session_file.exists():
                    session_file.unlink()
    
    def _save_session(self, session_id: str) -> None:
        """Save session to disk."""
        if not self.persist_path:
            return
        
        path = Path(self.persist_path)
        path.mkdir(parents=True, exist_ok=True)
        
        session_file = path / f"{session_id}.json"
        turns = self._sessions.get(session_id, [])
        
        with open(session_file, "w") as f:
            json.dump([t.to_dict() for t in turns], f, indent=2)
    
    def _load_session(self, session_id: str) -> None:
        """Load session from disk."""
        if not self.persist_path:
            return
        
        session_file = Path(self.persist_path) / f"{session_id}.json"
        if session_file.exists():
            with open(session_file, "r") as f:
                data = json.load(f)
                self._sessions[session_id] = [
                    ConversationTurn.from_dict(t) for t in data
                ]


# Singleton instance
_conversation_memory: Optional[ConversationMemory] = None


def get_conversation_memory() -> ConversationMemory:
    """Get or create the conversation memory instance."""
    global _conversation_memory
    if _conversation_memory is None:
        persist_path = "./data/conversations" if settings.enable_conversation_memory else None
        _conversation_memory = ConversationMemory(persist_path=persist_path)
    return _conversation_memory
