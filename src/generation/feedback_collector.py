"""
Feedback Collection System.
Stores and analyzes user feedback for continuous improvement.
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import sqlite3
import json
import logging

from ..config import settings

logger = logging.getLogger(__name__)


@dataclass
class FeedbackEntry:
    """Single feedback entry."""
    id: Optional[int] = None
    session_id: str = ""
    query: str = ""
    answer: str = ""
    rating: int = 0  # 1 = positive, 0 = negative
    feedback_text: Optional[str] = None
    sources_used: List[str] = field(default_factory=list)
    response_time_ms: float = 0
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "query": self.query,
            "answer": self.answer,
            "rating": self.rating,
            "feedback_text": self.feedback_text,
            "sources_used": self.sources_used,
            "response_time_ms": self.response_time_ms,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class FeedbackAnalytics:
    """Analytics from feedback data."""
    total_queries: int
    positive_ratings: int
    negative_ratings: int
    satisfaction_rate: float
    avg_response_time_ms: float
    common_negative_patterns: List[str]
    top_performing_queries: List[str]
    worst_performing_queries: List[str]


class FeedbackCollector:
    """
    Collects and analyzes user feedback for continuous improvement.
    
    Features:
    - SQLite-based persistent storage
    - Rating collection (thumbs up/down)
    - Text feedback support
    - Analytics and insights generation
    - Training data export
    """
    
    def __init__(self, db_path: str = None):
        self.db_path = db_path or settings.feedback_db_path
        self._init_database()
    
    def _init_database(self) -> None:
        """Initialize SQLite database."""
        path = Path(self.db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                rating INTEGER NOT NULL,
                feedback_text TEXT,
                sources_used TEXT,
                response_time_ms REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_session ON feedback(session_id)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_rating ON feedback(rating)
        """)
        
        conn.commit()
        conn.close()
        
        logger.info(f"Feedback database initialized at {self.db_path}")
    
    def add_feedback(
        self,
        session_id: str,
        query: str,
        answer: str,
        rating: int,
        feedback_text: Optional[str] = None,
        sources_used: List[str] = None,
        response_time_ms: float = 0,
    ) -> int:
        """
        Add a feedback entry.
        
        Returns:
            ID of the created feedback entry
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            """
            INSERT INTO feedback 
            (session_id, query, answer, rating, feedback_text, sources_used, response_time_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                query,
                answer,
                rating,
                feedback_text,
                json.dumps(sources_used or []),
                response_time_ms,
            )
        )
        
        feedback_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        logger.info(f"Feedback recorded: session={session_id}, rating={rating}")
        return feedback_id
    
    def get_feedback(
        self,
        session_id: Optional[str] = None,
        rating: Optional[int] = None,
        limit: int = 100,
    ) -> List[FeedbackEntry]:
        """Get feedback entries with optional filters."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        query = "SELECT * FROM feedback WHERE 1=1"
        params = []
        
        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        
        if rating is not None:
            query += " AND rating = ?"
            params.append(rating)
        
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()
        
        entries = []
        for row in rows:
            entries.append(FeedbackEntry(
                id=row[0],
                session_id=row[1],
                query=row[2],
                answer=row[3],
                rating=row[4],
                feedback_text=row[5],
                sources_used=json.loads(row[6]) if row[6] else [],
                response_time_ms=row[7] or 0,
                timestamp=datetime.fromisoformat(row[8]) if row[8] else datetime.now(),
            ))
        
        return entries
    
    def get_analytics(self) -> FeedbackAnalytics:
        """Generate analytics from feedback data."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Total queries
        cursor.execute("SELECT COUNT(*) FROM feedback")
        total = cursor.fetchone()[0]
        
        # Rating breakdown
        cursor.execute("SELECT COUNT(*) FROM feedback WHERE rating = 1")
        positive = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM feedback WHERE rating = 0")
        negative = cursor.fetchone()[0]
        
        # Average response time
        cursor.execute("SELECT AVG(response_time_ms) FROM feedback")
        avg_time = cursor.fetchone()[0] or 0
        
        # Common negative patterns (queries with negative ratings)
        cursor.execute(
            "SELECT query FROM feedback WHERE rating = 0 LIMIT 10"
        )
        negative_queries = [row[0] for row in cursor.fetchall()]
        
        # Top performing queries
        cursor.execute(
            "SELECT query FROM feedback WHERE rating = 1 LIMIT 5"
        )
        top_queries = [row[0] for row in cursor.fetchall()]
        
        # Worst performing queries
        cursor.execute(
            "SELECT query FROM feedback WHERE rating = 0 ORDER BY timestamp DESC LIMIT 5"
        )
        worst_queries = [row[0] for row in cursor.fetchall()]
        
        conn.close()
        
        satisfaction_rate = positive / total if total > 0 else 0
        
        return FeedbackAnalytics(
            total_queries=total,
            positive_ratings=positive,
            negative_ratings=negative,
            satisfaction_rate=satisfaction_rate,
            avg_response_time_ms=avg_time,
            common_negative_patterns=negative_queries,
            top_performing_queries=top_queries,
            worst_performing_queries=worst_queries,
        )
    
    def export_training_data(
        self,
        output_path: str,
        only_positive: bool = True,
    ) -> int:
        """
        Export feedback as training data for fine-tuning.
        
        Returns:
            Number of entries exported
        """
        entries = self.get_feedback(
            rating=1 if only_positive else None,
            limit=10000,
        )
        
        training_data = []
        for entry in entries:
            training_data.append({
                "query": entry.query,
                "response": entry.answer,
                "sources": entry.sources_used,
                "rating": entry.rating,
            })
        
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(training_data, f, indent=2)
        
        logger.info(f"Exported {len(training_data)} entries to {output_path}")
        return len(training_data)


# Singleton instance
_feedback_collector: Optional[FeedbackCollector] = None


def get_feedback_collector() -> FeedbackCollector:
    """Get or create the feedback collector instance."""
    global _feedback_collector
    if _feedback_collector is None:
        _feedback_collector = FeedbackCollector()
    return _feedback_collector
