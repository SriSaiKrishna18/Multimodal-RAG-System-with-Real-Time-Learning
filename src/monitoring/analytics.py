"""
Query Analytics for monitoring and metrics.
Tracks query patterns, latency, and usage statistics.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from collections import defaultdict
import statistics


@dataclass
class QueryMetric:
    """Single query metric record."""
    
    query: str
    timestamp: datetime
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    results_count: int
    intent: str = ""
    feedback: Optional[str] = None


class QueryAnalytics:
    """
    Analytics engine for RAG query metrics.
    Provides real-time statistics and historical analysis.
    """
    
    def __init__(self, max_history: int = 10000):
        self.max_history = max_history
        self._metrics: List[QueryMetric] = []
        self._hourly_counts: Dict[str, int] = defaultdict(int)
        self._intent_counts: Dict[str, int] = defaultdict(int)
    
    def record(
        self,
        query: str,
        retrieval_time_ms: float,
        generation_time_ms: float,
        results_count: int,
        intent: str = "",
    ) -> QueryMetric:
        """
        Record a query metric.
        
        Args:
            query: The query text
            retrieval_time_ms: Retrieval latency
            generation_time_ms: Generation latency
            results_count: Number of results returned
            intent: Detected query intent
            
        Returns:
            The recorded QueryMetric
        """
        metric = QueryMetric(
            query=query,
            timestamp=datetime.utcnow(),
            retrieval_time_ms=retrieval_time_ms,
            generation_time_ms=generation_time_ms,
            total_time_ms=retrieval_time_ms + generation_time_ms,
            results_count=results_count,
            intent=intent,
        )
        
        self._metrics.append(metric)
        
        # Update aggregates
        hour_key = metric.timestamp.strftime("%Y-%m-%d-%H")
        self._hourly_counts[hour_key] += 1
        
        if intent:
            self._intent_counts[intent] += 1
        
        # Trim history if needed
        if len(self._metrics) > self.max_history:
            self._metrics = self._metrics[-self.max_history:]
        
        return metric
    
    def record_feedback(self, query: str, feedback: str):
        """Record feedback for a recent query."""
        for metric in reversed(self._metrics[-100:]):
            if metric.query == query:
                metric.feedback = feedback
                break
    
    def get_summary(
        self,
        period_hours: int = 24,
    ) -> Dict[str, Any]:
        """
        Get summary statistics for the specified period.
        
        Args:
            period_hours: Number of hours to include
            
        Returns:
            Dictionary with summary statistics
        """
        cutoff = datetime.utcnow() - timedelta(hours=period_hours)
        recent = [m for m in self._metrics if m.timestamp > cutoff]
        
        if not recent:
            return {
                "period_hours": period_hours,
                "total_queries": 0,
                "avg_total_time_ms": 0,
                "avg_retrieval_time_ms": 0,
                "avg_generation_time_ms": 0,
                "p95_total_time_ms": 0,
                "p99_total_time_ms": 0,
                "queries_per_hour": 0,
            }
        
        total_times = [m.total_time_ms for m in recent]
        retrieval_times = [m.retrieval_time_ms for m in recent]
        generation_times = [m.generation_time_ms for m in recent]
        
        return {
            "period_hours": period_hours,
            "total_queries": len(recent),
            "avg_total_time_ms": statistics.mean(total_times),
            "avg_retrieval_time_ms": statistics.mean(retrieval_times),
            "avg_generation_time_ms": statistics.mean(generation_times),
            "p95_total_time_ms": self._percentile(total_times, 95),
            "p99_total_time_ms": self._percentile(total_times, 99),
            "queries_per_hour": len(recent) / period_hours,
        }
    
    def get_latency_distribution(
        self,
        period_hours: int = 24,
        buckets: List[int] = None,
    ) -> Dict[str, int]:
        """
        Get latency distribution for the specified period.
        
        Args:
            period_hours: Number of hours to include
            buckets: Latency bucket boundaries in ms
            
        Returns:
            Dictionary mapping bucket labels to counts
        """
        if buckets is None:
            buckets = [100, 200, 500, 1000, 2000, 5000]
        
        cutoff = datetime.utcnow() - timedelta(hours=period_hours)
        recent = [m for m in self._metrics if m.timestamp > cutoff]
        
        distribution = {}
        prev = 0
        for bucket in buckets:
            label = f"{prev}-{bucket}ms"
            distribution[label] = sum(
                1 for m in recent if prev <= m.total_time_ms < bucket
            )
            prev = bucket
        
        distribution[f">{buckets[-1]}ms"] = sum(
            1 for m in recent if m.total_time_ms >= buckets[-1]
        )
        
        return distribution
    
    def get_intent_distribution(self) -> Dict[str, int]:
        """Get distribution of query intents."""
        return dict(self._intent_counts)
    
    def get_recent_queries(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get most recent queries."""
        return [
            {
                "query": m.query[:100],
                "timestamp": m.timestamp.isoformat(),
                "total_time_ms": m.total_time_ms,
                "intent": m.intent,
                "feedback": m.feedback,
            }
            for m in reversed(self._metrics[-limit:])
        ]
    
    def get_slow_queries(
        self,
        threshold_ms: float = 1000,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Get queries exceeding latency threshold."""
        slow = [m for m in self._metrics if m.total_time_ms > threshold_ms]
        slow.sort(key=lambda m: m.total_time_ms, reverse=True)
        
        return [
            {
                "query": m.query[:100],
                "timestamp": m.timestamp.isoformat(),
                "total_time_ms": m.total_time_ms,
            }
            for m in slow[:limit]
        ]
    
    @staticmethod
    def _percentile(data: List[float], p: int) -> float:
        """Calculate percentile value."""
        if not data:
            return 0
        sorted_data = sorted(data)
        index = (len(sorted_data) - 1) * p / 100
        lower = int(index)
        upper = lower + 1
        if upper >= len(sorted_data):
            return sorted_data[-1]
        return sorted_data[lower] + (sorted_data[upper] - sorted_data[lower]) * (index - lower)
