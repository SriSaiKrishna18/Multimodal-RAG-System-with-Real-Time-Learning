"""
Feedback Store for user feedback collection.
Stores and manages user feedback for continuous learning.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Dict, Any
import uuid
import json
from pathlib import Path


@dataclass
class FeedbackRecord:
    """Single feedback record."""
    
    id: str
    query: str
    rating: int  # 1-5
    helpful: bool
    comment: Optional[str]
    timestamp: datetime
    metadata: Dict[str, Any] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "query": self.query,
            "rating": self.rating,
            "helpful": self.helpful,
            "comment": self.comment,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata or {},
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeedbackRecord":
        return cls(
            id=data["id"],
            query=data["query"],
            rating=data["rating"],
            helpful=data["helpful"],
            comment=data.get("comment"),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=data.get("metadata", {}),
        )


class FeedbackStore:
    """
    Store for user feedback with persistence.
    Used for continuous learning and system improvement.
    """
    
    def __init__(self, storage_path: Optional[str] = None):
        self.storage_path = Path(storage_path or "./data/feedback.json")
        self._records: List[FeedbackRecord] = []
        self._load()
    
    def _load(self):
        """Load feedback from storage."""
        if self.storage_path.exists():
            try:
                with open(self.storage_path, "r") as f:
                    data = json.load(f)
                    self._records = [
                        FeedbackRecord.from_dict(r) for r in data
                    ]
            except (json.JSONDecodeError, KeyError):
                self._records = []
    
    def _save(self):
        """Save feedback to storage."""
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.storage_path, "w") as f:
            json.dump([r.to_dict() for r in self._records], f, indent=2)
    
    def add(
        self,
        query: str,
        rating: int,
        helpful: bool,
        comment: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> FeedbackRecord:
        """
        Add a feedback record.
        
        Args:
            query: The query text
            rating: Rating 1-5
            helpful: Was response helpful
            comment: Optional user comment
            metadata: Additional metadata
            
        Returns:
            The created FeedbackRecord
        """
        record = FeedbackRecord(
            id=str(uuid.uuid4())[:8],
            query=query,
            rating=max(1, min(5, rating)),
            helpful=helpful,
            comment=comment,
            timestamp=datetime.utcnow(),
            metadata=metadata,
        )
        
        self._records.append(record)
        self._save()
        
        return record
    
    def get_all(
        self,
        limit: Optional[int] = None,
        helpful_only: bool = False,
    ) -> List[FeedbackRecord]:
        """Get feedback records."""
        records = self._records
        
        if helpful_only:
            records = [r for r in records if r.helpful]
        
        if limit:
            records = records[-limit:]
        
        return records
    
    def get_negative_feedback(self, limit: int = 100) -> List[FeedbackRecord]:
        """Get negative feedback for analysis."""
        negative = [r for r in self._records if not r.helpful or r.rating <= 2]
        return negative[-limit:]
    
    def get_summary(self) -> Dict[str, Any]:
        """Get feedback summary statistics."""
        if not self._records:
            return {
                "total_feedback": 0,
                "helpful_rate": 0,
                "avg_rating": 0,
                "rating_distribution": {},
            }
        
        helpful_count = sum(1 for r in self._records if r.helpful)
        ratings = [r.rating for r in self._records]
        
        rating_dist = {}
        for rating in range(1, 6):
            rating_dist[rating] = sum(1 for r in ratings if r == rating)
        
        return {
            "total_feedback": len(self._records),
            "helpful_rate": helpful_count / len(self._records),
            "avg_rating": sum(ratings) / len(ratings),
            "rating_distribution": rating_dist,
        }
    
    def get_training_data(self) -> List[Dict[str, Any]]:
        """
        Get feedback data formatted for model training/fine-tuning.
        Returns positive examples (helpful=True, rating>=4).
        """
        positive = [
            r for r in self._records 
            if r.helpful and r.rating >= 4
        ]
        
        return [
            {
                "query": r.query,
                "rating": r.rating,
                "metadata": r.metadata,
            }
            for r in positive
        ]
    
    def clear(self):
        """Clear all feedback records."""
        self._records = []
        if self.storage_path.exists():
            self.storage_path.unlink()
