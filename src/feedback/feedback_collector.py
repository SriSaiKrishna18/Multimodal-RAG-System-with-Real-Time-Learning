"""
Feedback collection and storage for continuous learning.
Tracks user interactions, ratings, and generates training signals.
"""

import sqlite3
import json
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class FeedbackEntry:
    """A single feedback entry from user interaction."""
    query: str
    answer: str
    retrieved_chunk_ids: List[str]
    rating: int  # 1-5
    helpful: bool
    feedback_text: Optional[str] = None
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    timestamp: str = ""
    session_id: Optional[str] = None
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict:
        return asdict(self)


class FeedbackCollector:
    """
    Collects and stores user feedback for RAG system improvement.
    
    Features:
    - SQLite storage for persistence
    - Chunk performance tracking
    - Training signal generation
    - Analytics queries
    """
    
    def __init__(self, db_path: str = "data/feedback.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    def _init_db(self):
        """Initialize database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Main interactions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                session_id TEXT,
                query TEXT NOT NULL,
                answer TEXT,
                retrieved_chunks TEXT,
                rating INTEGER,
                helpful INTEGER,
                feedback_text TEXT,
                retrieval_time_ms REAL,
                generation_time_ms REAL
            )
        ''')
        
        # Chunk performance tracking
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chunk_performance (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT,
                times_retrieved INTEGER DEFAULT 0,
                times_relevant INTEGER DEFAULT 0,
                total_rating_sum INTEGER DEFAULT 0,
                rating_count INTEGER DEFAULT 0,
                last_updated DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Query patterns for understanding user needs
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS query_patterns (
                query_hash TEXT PRIMARY KEY,
                query_text TEXT,
                query_count INTEGER DEFAULT 1,
                avg_rating REAL,
                avg_helpful REAL,
                last_seen DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Daily metrics for trend analysis
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS daily_metrics (
                date TEXT PRIMARY KEY,
                total_queries INTEGER DEFAULT 0,
                avg_rating REAL,
                avg_retrieval_ms REAL,
                avg_generation_ms REAL,
                helpful_count INTEGER DEFAULT 0,
                unhelpful_count INTEGER DEFAULT 0
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def log_interaction(self, entry: FeedbackEntry):
        """Store a user interaction."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Insert interaction
        cursor.execute('''
            INSERT INTO interactions 
            (timestamp, session_id, query, answer, retrieved_chunks, 
             rating, helpful, feedback_text, retrieval_time_ms, generation_time_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            entry.timestamp,
            entry.session_id,
            entry.query,
            entry.answer,
            json.dumps(entry.retrieved_chunk_ids),
            entry.rating,
            1 if entry.helpful else 0,
            entry.feedback_text,
            entry.retrieval_time_ms,
            entry.generation_time_ms,
        ))
        
        interaction_id = cursor.lastrowid
        
        # Update chunk performance
        for chunk_id in entry.retrieved_chunk_ids:
            is_relevant = entry.rating >= 4
            cursor.execute('''
                INSERT INTO chunk_performance (chunk_id, times_retrieved, times_relevant, total_rating_sum, rating_count, last_updated)
                VALUES (?, 1, ?, ?, 1, CURRENT_TIMESTAMP)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    times_retrieved = times_retrieved + 1,
                    times_relevant = times_relevant + ?,
                    total_rating_sum = total_rating_sum + ?,
                    rating_count = rating_count + 1,
                    last_updated = CURRENT_TIMESTAMP
            ''', (chunk_id, 1 if is_relevant else 0, entry.rating, 
                  1 if is_relevant else 0, entry.rating))
        
        # Update query patterns
        import hashlib
        query_hash = hashlib.md5(entry.query.lower().strip().encode()).hexdigest()
        cursor.execute('''
            INSERT INTO query_patterns (query_hash, query_text, query_count, avg_rating, avg_helpful, last_seen)
            VALUES (?, ?, 1, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(query_hash) DO UPDATE SET
                query_count = query_count + 1,
                avg_rating = (avg_rating * query_count + ?) / (query_count + 1),
                avg_helpful = (avg_helpful * query_count + ?) / (query_count + 1),
                last_seen = CURRENT_TIMESTAMP
        ''', (query_hash, entry.query, entry.rating, 1.0 if entry.helpful else 0.0,
              entry.rating, 1.0 if entry.helpful else 0.0))
        
        # Update daily metrics
        date_str = datetime.now().strftime('%Y-%m-%d')
        cursor.execute('''
            INSERT INTO daily_metrics (date, total_queries, avg_rating, avg_retrieval_ms, avg_generation_ms, helpful_count, unhelpful_count)
            VALUES (?, 1, ?, ?, ?, ?, ?)
            ON CONFLICT(date) DO UPDATE SET
                total_queries = total_queries + 1,
                avg_rating = (avg_rating * total_queries + ?) / (total_queries + 1),
                avg_retrieval_ms = (avg_retrieval_ms * total_queries + ?) / (total_queries + 1),
                avg_generation_ms = (avg_generation_ms * total_queries + ?) / (total_queries + 1),
                helpful_count = helpful_count + ?,
                unhelpful_count = unhelpful_count + ?
        ''', (date_str, entry.rating, entry.retrieval_time_ms, entry.generation_time_ms,
              1 if entry.helpful else 0, 0 if entry.helpful else 1,
              entry.rating, entry.retrieval_time_ms, entry.generation_time_ms,
              1 if entry.helpful else 0, 0 if entry.helpful else 1))
        
        conn.commit()
        conn.close()
        
        return interaction_id
    
    def get_recent_interactions(self, limit: int = 100) -> List[Dict]:
        """Get recent interactions for review."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT timestamp, query, rating, helpful, feedback_text, 
                   retrieval_time_ms, generation_time_ms
            FROM interactions
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [
            {
                "timestamp": row[0],
                "query": row[1],
                "rating": row[2],
                "helpful": bool(row[3]),
                "feedback_text": row[4],
                "retrieval_time_ms": row[5],
                "generation_time_ms": row[6],
            }
            for row in rows
        ]
    
    def get_low_performing_chunks(self, min_retrievals: int = 5) -> List[Dict]:
        """
        Get chunks that are frequently retrieved but poorly rated.
        These are candidates for re-chunking or removal.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT chunk_id, times_retrieved, times_relevant,
                   CAST(times_relevant AS FLOAT) / times_retrieved as relevance_rate,
                   CAST(total_rating_sum AS FLOAT) / rating_count as avg_rating
            FROM chunk_performance
            WHERE times_retrieved >= ?
            ORDER BY relevance_rate ASC, avg_rating ASC
            LIMIT 20
        ''', (min_retrievals,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [
            {
                "chunk_id": row[0],
                "times_retrieved": row[1],
                "times_relevant": row[2],
                "relevance_rate": round(row[3], 3),
                "avg_rating": round(row[4], 2),
            }
            for row in rows
        ]
    
    def get_high_performing_chunks(self, min_retrievals: int = 3) -> List[Dict]:
        """Get chunks that consistently perform well."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT chunk_id, times_retrieved, times_relevant,
                   CAST(times_relevant AS FLOAT) / times_retrieved as relevance_rate,
                   CAST(total_rating_sum AS FLOAT) / rating_count as avg_rating
            FROM chunk_performance
            WHERE times_retrieved >= ?
            ORDER BY avg_rating DESC, relevance_rate DESC
            LIMIT 20
        ''', (min_retrievals,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [
            {
                "chunk_id": row[0],
                "times_retrieved": row[1],
                "times_relevant": row[2],
                "relevance_rate": round(row[3], 3),
                "avg_rating": round(row[4], 2),
            }
            for row in rows
        ]
    
    def get_common_queries(self, limit: int = 20) -> List[Dict]:
        """Get most common queries with their performance."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT query_text, query_count, avg_rating, avg_helpful
            FROM query_patterns
            ORDER BY query_count DESC
            LIMIT ?
        ''', (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [
            {
                "query": row[0],
                "count": row[1],
                "avg_rating": round(row[2], 2) if row[2] else None,
                "helpful_rate": round(row[3], 2) if row[3] else None,
            }
            for row in rows
        ]
    
    def get_training_data(self, min_rating: int = 4) -> List[Dict]:
        """
        Generate training data for reranker fine-tuning.
        Returns query-chunk pairs with relevance labels.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT query, retrieved_chunks, rating
            FROM interactions
            WHERE rating IS NOT NULL
        ''')
        
        training_data = []
        for row in cursor.fetchall():
            query = row[0]
            chunks = json.loads(row[1]) if row[1] else []
            rating = row[2]
            
            label = 1 if rating >= min_rating else 0
            
            for chunk_id in chunks:
                training_data.append({
                    "query": query,
                    "chunk_id": chunk_id,
                    "label": label,
                    "rating": rating,
                })
        
        conn.close()
        return training_data
    
    def get_summary(self) -> Dict:
        """Get overall feedback summary statistics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*), AVG(rating), AVG(helpful) FROM interactions')
        row = cursor.fetchone()
        
        total_interactions = row[0] or 0
        avg_rating = round(row[1], 2) if row[1] else None
        helpful_rate = round(row[2], 2) if row[2] else None
        
        cursor.execute('SELECT COUNT(*) FROM chunk_performance')
        tracked_chunks = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            "total_interactions": total_interactions,
            "avg_rating": avg_rating,
            "helpful_rate": helpful_rate,
            "tracked_chunks": tracked_chunks,
        }
