"""
Query Processor for understanding and enhancing user queries.
Implements query rewriting, intent classification, and entity extraction.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum


class QueryIntent(str, Enum):
    """Types of query intents."""
    FACTUAL = "factual"  # Looking for specific facts
    PROCEDURAL = "procedural"  # How to do something
    CONCEPTUAL = "conceptual"  # Understanding concepts
    COMPARATIVE = "comparative"  # Comparing things
    TROUBLESHOOTING = "troubleshooting"  # Fixing problems
    CODE = "code"  # Looking for code/implementation
    GENERAL = "general"  # General query


@dataclass
class ProcessedQuery:
    """Represents a processed and enhanced query."""
    
    original_query: str
    processed_query: str
    intent: QueryIntent
    keywords: List[str]
    entities: Dict[str, List[str]]
    filters: Dict[str, Any]
    sub_queries: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_query": self.original_query,
            "processed_query": self.processed_query,
            "intent": self.intent.value,
            "keywords": self.keywords,
            "entities": self.entities,
            "filters": self.filters,
            "sub_queries": self.sub_queries,
        }


class QueryProcessor:
    """
    Processes and enhances user queries for better retrieval.
    
    Features:
    - Query expansion with synonyms
    - Intent classification
    - Entity extraction
    - Query decomposition for complex queries
    """
    
    # Intent detection patterns
    INTENT_PATTERNS = {
        QueryIntent.PROCEDURAL: [
            r'^how\s+(do|can|to|should)',
            r'^what\s+are\s+the\s+steps',
            r'guide\s+to',
            r'tutorial',
        ],
        QueryIntent.TROUBLESHOOTING: [
            r'^why\s+(does|is|are|do)',
            r'error',
            r'fix\s+(the|this|my)',
            r'not\s+working',
            r'problem\s+with',
            r'issue',
        ],
        QueryIntent.COMPARATIVE: [
            r'vs\.?',
            r'versus',
            r'difference\s+between',
            r'compare',
            r'better\s+than',
            r'which\s+(is|should)',
        ],
        QueryIntent.CONCEPTUAL: [
            r'^what\s+is',
            r'^what\s+are',
            r'^explain',
            r'^describe',
            r'concept\s+of',
            r'definition',
        ],
        QueryIntent.CODE: [
            r'code',
            r'implement',
            r'function',
            r'class',
            r'example',
            r'snippet',
            r'syntax',
        ],
        QueryIntent.FACTUAL: [
            r'^when',
            r'^where',
            r'^who',
            r'^which',
            r'^how\s+many',
            r'^how\s+much',
        ],
    }
    
    # Common query expansions
    EXPANSIONS = {
        "ml": ["machine learning", "ML"],
        "ai": ["artificial intelligence", "AI"],
        "llm": ["large language model", "LLM"],
        "nlp": ["natural language processing", "NLP"],
        "api": ["application programming interface", "API"],
        "db": ["database", "DB"],
        "ui": ["user interface", "UI"],
        "ux": ["user experience", "UX"],
    }
    
    # Stop words for keyword extraction
    STOP_WORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "must", "shall", "can", "need", "dare",
        "ought", "used", "to", "of", "in", "for", "on", "with", "at", "by",
        "from", "as", "into", "through", "during", "before", "after", "above",
        "below", "between", "under", "again", "further", "then", "once",
        "here", "there", "when", "where", "why", "how", "all", "each", "few",
        "more", "most", "other", "some", "such", "no", "nor", "not", "only",
        "own", "same", "so", "than", "too", "very", "just", "and", "but",
        "if", "or", "because", "until", "while", "about", "what", "which",
        "this", "that", "these", "those", "i", "me", "my", "we", "our",
        "you", "your", "he", "him", "she", "her", "it", "its", "they", "them",
    }
    
    def __init__(self, expand_queries: bool = True):
        self.expand_queries = expand_queries
        self._compiled_patterns = {
            intent: [re.compile(p, re.IGNORECASE) for p in patterns]
            for intent, patterns in self.INTENT_PATTERNS.items()
        }
    
    def process(self, query: str) -> ProcessedQuery:
        """
        Process a query and extract structured information.
        
        Args:
            query: Raw user query
            
        Returns:
            ProcessedQuery with enhanced information
        """
        # Clean query
        cleaned = self._clean_query(query)
        
        # Detect intent
        intent = self._detect_intent(cleaned)
        
        # Extract keywords
        keywords = self._extract_keywords(cleaned)
        
        # Extract entities
        entities = self._extract_entities(cleaned)
        
        # Expand query if enabled
        processed = self._expand_query(cleaned) if self.expand_queries else cleaned
        
        # Extract any filters from query
        filters = self._extract_filters(cleaned)
        
        # Decompose complex queries
        sub_queries = self._decompose_query(cleaned)
        
        return ProcessedQuery(
            original_query=query,
            processed_query=processed,
            intent=intent,
            keywords=keywords,
            entities=entities,
            filters=filters,
            sub_queries=sub_queries,
        )
    
    def _clean_query(self, query: str) -> str:
        """Clean and normalize a query."""
        # Remove extra whitespace
        query = " ".join(query.split())
        
        # Remove special characters except those useful in queries
        query = re.sub(r'[^\w\s\-\.\?\!\'\"]', ' ', query)
        
        return query.strip()
    
    def _detect_intent(self, query: str) -> QueryIntent:
        """Detect the intent of a query."""
        for intent, patterns in self._compiled_patterns.items():
            for pattern in patterns:
                if pattern.search(query):
                    return intent
        
        return QueryIntent.GENERAL
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract meaningful keywords from query."""
        words = query.lower().split()
        keywords = []
        
        for word in words:
            # Clean punctuation
            word = re.sub(r'[^\w]', '', word)
            
            if word and word not in self.STOP_WORDS and len(word) > 2:
                keywords.append(word)
        
        return keywords
    
    def _extract_entities(self, query: str) -> Dict[str, List[str]]:
        """Extract named entities from query."""
        entities = {
            "technologies": [],
            "concepts": [],
            "actions": [],
        }
        
        # Technology patterns
        tech_pattern = re.compile(
            r'\b(Python|JavaScript|TypeScript|Java|Rust|Go|Ruby|'
            r'React|Vue|Angular|Node\.js|FastAPI|Django|Flask|'
            r'Docker|Kubernetes|AWS|Azure|GCP|'
            r'MongoDB|PostgreSQL|MySQL|Redis|Elasticsearch|'
            r'TensorFlow|PyTorch|OpenAI|GPT|BERT|LLaMA|'
            r'RAG|embedding|vector|transformer)\b',
            re.IGNORECASE
        )
        
        tech_matches = tech_pattern.findall(query)
        entities["technologies"] = list(set(tech_matches))
        
        # Action patterns (verbs)
        action_pattern = re.compile(
            r'\b(create|build|implement|configure|deploy|debug|'
            r'optimize|test|install|setup|run|execute)\b',
            re.IGNORECASE
        )
        
        action_matches = action_pattern.findall(query)
        entities["actions"] = list(set(action_matches))
        
        return entities
    
    def _expand_query(self, query: str) -> str:
        """Expand query with synonyms and related terms."""
        expanded = query
        
        for abbrev, expansions in self.EXPANSIONS.items():
            pattern = re.compile(rf'\b{abbrev}\b', re.IGNORECASE)
            if pattern.search(query):
                # Add first expansion as alternative
                expanded = f"{expanded} ({expansions[0]})"
        
        return expanded
    
    def _extract_filters(self, query: str) -> Dict[str, Any]:
        """Extract filter conditions from query."""
        filters = {}
        
        # Language filter
        lang_pattern = re.compile(r'\bin\s+(python|javascript|typescript|java|rust|go|ruby)\b', re.I)
        lang_match = lang_pattern.search(query)
        if lang_match:
            filters["language"] = lang_match.group(1).lower()
        
        # File type filter
        file_pattern = re.compile(r'\b(pdf|markdown|code|image)s?\b', re.I)
        file_match = file_pattern.search(query)
        if file_match:
            filters["file_type"] = file_match.group(1).lower()
        
        # Recency filter
        recency_pattern = re.compile(r'\b(recent|latest|new|last\s+\d+\s+(days?|weeks?|months?))\b', re.I)
        if recency_pattern.search(query):
            filters["recent"] = True
        
        return filters
    
    def _decompose_query(self, query: str) -> List[str]:
        """
        Decompose complex queries into sub-queries.
        Useful for multi-part questions.
        """
        sub_queries = []
        
        # Split on conjunctions that indicate multiple questions
        parts = re.split(r'\s+and\s+also\s+|\s+and\s+|\s+also\s+', query, flags=re.I)
        
        if len(parts) > 1:
            sub_queries = [p.strip() for p in parts if p.strip()]
        
        # Also check for question marks indicating multiple questions
        elif query.count('?') > 1:
            q_parts = query.split('?')
            sub_queries = [p.strip() + '?' for p in q_parts if p.strip()]
        
        return sub_queries
    
    def rewrite_for_retrieval(self, query: str, context: Optional[str] = None) -> str:
        """
        Rewrite a query to be more effective for retrieval.
        Optionally uses conversation context.
        """
        processed = self.process(query)
        
        # For procedural queries, add action words
        if processed.intent == QueryIntent.PROCEDURAL:
            if not any(w in query.lower() for w in ["step", "guide", "tutorial", "how"]):
                return f"step by step guide: {query}"
        
        # For code queries, add implementation keywords
        if processed.intent == QueryIntent.CODE:
            if not any(w in query.lower() for w in ["example", "code", "implementation"]):
                return f"code example: {query}"
        
        # For troubleshooting, add solution keywords
        if processed.intent == QueryIntent.TROUBLESHOOTING:
            if not any(w in query.lower() for w in ["solution", "fix", "resolve"]):
                return f"{query} solution"
        
        return processed.processed_query
    
    def estimate_difficulty(self, query: str) -> str:
        """
        Estimate query difficulty for adaptive retrieval.
        
        Returns: 'easy', 'medium', or 'hard'
        """
        processed = self.process(query)
        
        # Factors that increase difficulty
        difficulty_score = 0
        
        # Word count (longer queries are often more complex)
        word_count = len(query.split())
        if word_count > 15:
            difficulty_score += 2
        elif word_count > 8:
            difficulty_score += 1
        
        # Multiple sub-queries
        if len(processed.sub_queries) > 1:
            difficulty_score += 2
        
        # Comparative queries are harder
        if processed.intent == QueryIntent.COMPARATIVE:
            difficulty_score += 1
        
        # Multiple entities to track
        entity_count = sum(len(v) for v in processed.entities.values())
        if entity_count > 2:
            difficulty_score += 1
        
        # Questions requiring synthesis
        synthesis_patterns = [
            r'relationship between',
            r'compare.*and',
            r'differences?.*between',
            r'pros and cons',
            r'advantages.*disadvantages',
        ]
        for pattern in synthesis_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                difficulty_score += 2
                break
        
        # Categorize
        if difficulty_score >= 4:
            return "hard"
        elif difficulty_score >= 2:
            return "medium"
        else:
            return "easy"
    
    def get_query_variations(self, query: str, num_variations: int = 3) -> List[str]:
        """
        Generate query variations for robust retrieval.
        Useful for query augmentation in hybrid search.
        """
        variations = [query]
        processed = self.process(query)
        
        # Variation 1: Keywords only
        if processed.keywords:
            variations.append(" ".join(processed.keywords))
        
        # Variation 2: Rewritten for retrieval
        rewritten = self.rewrite_for_retrieval(query)
        if rewritten != query:
            variations.append(rewritten)
        
        # Variation 3: Question to statement
        statement = self._question_to_statement(query)
        if statement != query:
            variations.append(statement)
        
        # Variation 4: Expanded form
        if processed.processed_query != query:
            variations.append(processed.processed_query)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_variations = []
        for v in variations:
            if v not in seen:
                seen.add(v)
                unique_variations.append(v)
        
        return unique_variations[:num_variations]
    
    def _question_to_statement(self, query: str) -> str:
        """Convert a question to a statement form."""
        # Remove question words
        statement = re.sub(r'^(what|how|why|when|where|who|which)\s+(is|are|was|were|do|does|did|can|could|should|would)\s*', '', query, flags=re.IGNORECASE)
        
        # Remove trailing question mark
        statement = statement.rstrip('?').strip()
        
        # Capitalize first letter
        if statement:
            statement = statement[0].upper() + statement[1:]
        
        return statement if statement != query.rstrip('?') else query
    
    def analyze_query(self, query: str) -> Dict[str, Any]:
        """
        Comprehensive query analysis for debugging and optimization.
        Returns all extracted features.
        """
        processed = self.process(query)
        
        return {
            "original": query,
            "processed": processed.processed_query,
            "intent": processed.intent.value,
            "difficulty": self.estimate_difficulty(query),
            "keywords": processed.keywords,
            "entities": processed.entities,
            "filters": processed.filters,
            "sub_queries": processed.sub_queries,
            "variations": self.get_query_variations(query),
            "word_count": len(query.split()),
            "has_question_mark": "?" in query,
        }
