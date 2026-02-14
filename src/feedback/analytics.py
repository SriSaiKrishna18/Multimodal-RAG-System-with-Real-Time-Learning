"""
Feedback analytics for understanding system performance and user patterns.
"""

import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from pathlib import Path


class FeedbackAnalytics:
    """
    Analytics dashboard for RAG system feedback.
    
    Provides insights into:
    - Performance trends over time
    - Query patterns and failures
    - Chunk performance analysis
    - Improvement opportunities
    """
    
    def __init__(self, db_path: str = "data/feedback.db"):
        self.db_path = Path(db_path)
    
    def get_performance_trends(self, days: int = 30) -> Dict:
        """Get performance trends over the last N days."""
        if not self.db_path.exists():
            return {"daily_metrics": [], "summary": {}}
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cutoff = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        
        cursor.execute('''
            SELECT date, total_queries, avg_rating, avg_retrieval_ms, 
                   avg_generation_ms, helpful_count, unhelpful_count
            FROM daily_metrics
            WHERE date >= ?
            ORDER BY date ASC
        ''', (cutoff,))
        
        rows = cursor.fetchall()
        conn.close()
        
        daily_metrics = [
            {
                "date": row[0],
                "queries": row[1],
                "avg_rating": round(row[2], 2) if row[2] else None,
                "avg_retrieval_ms": round(row[3], 2) if row[3] else None,
                "avg_generation_ms": round(row[4], 2) if row[4] else None,
                "helpful_rate": round(row[5] / (row[5] + row[6]), 2) if (row[5] + row[6]) > 0 else None,
            }
            for row in rows
        ]
        
        # Calculate summary
        if daily_metrics:
            total_queries = sum(m["queries"] for m in daily_metrics)
            avg_rating = sum(m["avg_rating"] or 0 for m in daily_metrics) / len(daily_metrics)
            
            summary = {
                "total_queries": total_queries,
                "avg_daily_queries": round(total_queries / len(daily_metrics), 1),
                "avg_rating": round(avg_rating, 2),
                "trend": self._calculate_trend(daily_metrics),
            }
        else:
            summary = {}
        
        return {
            "daily_metrics": daily_metrics,
            "summary": summary,
        }
    
    def _calculate_trend(self, daily_metrics: List[Dict]) -> str:
        """Calculate if metrics are improving, stable, or declining."""
        if len(daily_metrics) < 7:
            return "insufficient_data"
        
        # Compare last 7 days to previous 7 days
        recent = daily_metrics[-7:]
        previous = daily_metrics[-14:-7] if len(daily_metrics) >= 14 else daily_metrics[:7]
        
        recent_avg = sum(m["avg_rating"] or 0 for m in recent) / len(recent)
        previous_avg = sum(m["avg_rating"] or 0 for m in previous) / len(previous)
        
        diff = recent_avg - previous_avg
        
        if diff > 0.2:
            return "improving"
        elif diff < -0.2:
            return "declining"
        else:
            return "stable"
    
    def get_failure_analysis(self) -> Dict:
        """Analyze query failures and low-rated responses."""
        if not self.db_path.exists():
            return {"low_rated_queries": [], "common_issues": []}
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get low-rated queries
        cursor.execute('''
            SELECT query, rating, feedback_text, timestamp
            FROM interactions
            WHERE rating <= 2
            ORDER BY timestamp DESC
            LIMIT 50
        ''')
        
        low_rated = [
            {
                "query": row[0],
                "rating": row[1],
                "feedback": row[2],
                "timestamp": row[3],
            }
            for row in cursor.fetchall()
        ]
        
        # Categorize issues based on feedback
        issues = {
            "no_relevant_docs": 0,
            "wrong_answer": 0,
            "incomplete": 0,
            "slow": 0,
            "other": 0,
        }
        
        for item in low_rated:
            feedback = (item.get("feedback") or "").lower()
            if "not found" in feedback or "no document" in feedback:
                issues["no_relevant_docs"] += 1
            elif "wrong" in feedback or "incorrect" in feedback:
                issues["wrong_answer"] += 1
            elif "incomplete" in feedback or "missing" in feedback:
                issues["incomplete"] += 1
            elif "slow" in feedback or "long" in feedback:
                issues["slow"] += 1
            else:
                issues["other"] += 1
        
        conn.close()
        
        return {
            "low_rated_queries": low_rated[:20],  # Top 20
            "common_issues": issues,
            "total_failures": len(low_rated),
        }
    
    def get_chunk_health_report(self) -> Dict:
        """Analyze chunk performance health."""
        if not self.db_path.exists():
            return {"healthy": 0, "degraded": 0, "problematic": 0, "chunks": []}
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT chunk_id, times_retrieved, times_relevant,
                   CAST(total_rating_sum AS FLOAT) / NULLIF(rating_count, 0) as avg_rating
            FROM chunk_performance
            WHERE times_retrieved >= 3
            ORDER BY avg_rating ASC
        ''')
        
        chunks = cursor.fetchall()
        conn.close()
        
        healthy = 0
        degraded = 0
        problematic = 0
        
        chunk_details = []
        for row in chunks:
            chunk_id, retrieved, relevant, avg_rating = row
            relevance_rate = relevant / retrieved if retrieved > 0 else 0
            
            if avg_rating and avg_rating >= 4:
                healthy += 1
                status = "healthy"
            elif avg_rating and avg_rating >= 2.5:
                degraded += 1
                status = "degraded"
            else:
                problematic += 1
                status = "problematic"
            
            chunk_details.append({
                "chunk_id": chunk_id,
                "times_retrieved": retrieved,
                "relevance_rate": round(relevance_rate, 2),
                "avg_rating": round(avg_rating, 2) if avg_rating else None,
                "status": status,
            })
        
        return {
            "healthy": healthy,
            "degraded": degraded,
            "problematic": problematic,
            "chunks": chunk_details[:50],  # Top 50 for review
        }
    
    def get_query_insights(self) -> Dict:
        """Analyze query patterns and user needs."""
        if not self.db_path.exists():
            return {"popular_queries": [], "failed_queries": [], "patterns": {}}
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Popular queries
        cursor.execute('''
            SELECT query_text, query_count, avg_rating, avg_helpful
            FROM query_patterns
            ORDER BY query_count DESC
            LIMIT 20
        ''')
        
        popular = [
            {
                "query": row[0],
                "count": row[1],
                "avg_rating": round(row[2], 2) if row[2] else None,
            }
            for row in cursor.fetchall()
        ]
        
        # Failed queries (low avg rating)
        cursor.execute('''
            SELECT query_text, query_count, avg_rating
            FROM query_patterns
            WHERE avg_rating < 3
            ORDER BY query_count DESC
            LIMIT 20
        ''')
        
        failed = [
            {
                "query": row[0],
                "count": row[1],
                "avg_rating": round(row[2], 2) if row[2] else None,
            }
            for row in cursor.fetchall()
        ]
        
        conn.close()
        
        return {
            "popular_queries": popular,
            "failed_queries": failed,
        }
    
    def generate_improvement_recommendations(self) -> List[Dict]:
        """Generate actionable recommendations based on analytics."""
        recommendations = []
        
        # Analyze failure patterns
        failures = self.get_failure_analysis()
        if failures.get("common_issues", {}).get("no_relevant_docs", 0) > 5:
            recommendations.append({
                "priority": "high",
                "category": "content",
                "issue": "Many queries find no relevant documents",
                "recommendation": "Review document coverage and consider adding more content",
                "metric": f"{failures['common_issues']['no_relevant_docs']} failures",
            })
        
        if failures.get("common_issues", {}).get("wrong_answer", 0) > 3:
            recommendations.append({
                "priority": "high",
                "category": "accuracy",
                "issue": "Users reporting incorrect answers",
                "recommendation": "Review prompt engineering and context building",
                "metric": f"{failures['common_issues']['wrong_answer']} wrong answers",
            })
        
        # Analyze chunk health
        chunk_health = self.get_chunk_health_report()
        if chunk_health.get("problematic", 0) > chunk_health.get("healthy", 0) * 0.2:
            recommendations.append({
                "priority": "medium",
                "category": "indexing",
                "issue": f"{chunk_health['problematic']} chunks performing poorly",
                "recommendation": "Re-chunk problematic documents or adjust chunk size",
                "metric": f"{chunk_health['problematic']} / {chunk_health['healthy'] + chunk_health['degraded'] + chunk_health['problematic']} chunks",
            })
        
        # Analyze trends
        trends = self.get_performance_trends(14)
        if trends.get("summary", {}).get("trend") == "declining":
            recommendations.append({
                "priority": "high",
                "category": "overall",
                "issue": "System performance declining over time",
                "recommendation": "Review recent changes and user feedback",
                "metric": "Rating trend declining",
            })
        
        return recommendations
    
    def get_dashboard_data(self) -> Dict:
        """Get all data needed for analytics dashboard."""
        return {
            "performance_trends": self.get_performance_trends(),
            "failure_analysis": self.get_failure_analysis(),
            "chunk_health": self.get_chunk_health_report(),
            "query_insights": self.get_query_insights(),
            "recommendations": self.generate_improvement_recommendations(),
        }
