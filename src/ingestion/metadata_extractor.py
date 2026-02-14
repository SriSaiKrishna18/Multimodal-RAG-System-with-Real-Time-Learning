"""
Metadata Extraction from documents.
Extracts entities, tags, and structured information.
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime


@dataclass
class ExtractedMetadata:
    """Container for extracted metadata."""
    
    title: str = ""
    description: str = ""
    keywords: List[str] = field(default_factory=list)
    entities: Dict[str, List[str]] = field(default_factory=dict)
    dates: List[str] = field(default_factory=list)
    urls: List[str] = field(default_factory=list)
    emails: List[str] = field(default_factory=list)
    code_references: List[str] = field(default_factory=list)
    headings: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "title": self.title,
            "description": self.description,
            "keywords": self.keywords,
            "entities": self.entities,
            "dates": self.dates,
            "urls": self.urls,
            "emails": self.emails,
            "code_references": self.code_references,
            "headings": self.headings,
        }


class MetadataExtractor:
    """
    Extract structured metadata from document content.
    Uses regex patterns and heuristics for extraction.
    """
    
    # Common patterns
    EMAIL_PATTERN = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
    URL_PATTERN = re.compile(r'https?://[^\s<>"{}|\\^`\[\]]+')
    DATE_PATTERNS = [
        re.compile(r'\b\d{4}-\d{2}-\d{2}\b'),  # ISO format
        re.compile(r'\b\d{1,2}/\d{1,2}/\d{4}\b'),  # US format
        re.compile(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b', re.I),
    ]
    CODE_REF_PATTERN = re.compile(r'`([^`]+)`')
    HEADING_PATTERN = re.compile(r'^#{1,6}\s+(.+)$', re.MULTILINE)
    
    # Technical terms for keyword extraction
    TECH_TERMS = {
        "python", "javascript", "typescript", "java", "rust", "go", "ruby",
        "api", "rest", "graphql", "database", "sql", "nosql", "mongodb",
        "docker", "kubernetes", "aws", "azure", "gcp", "cloud",
        "machine learning", "deep learning", "neural network", "nlp", "llm",
        "rag", "embedding", "vector", "transformer", "bert", "gpt",
        "react", "vue", "angular", "nodejs", "fastapi", "django", "flask",
    }
    
    def __init__(self, extract_entities: bool = True):
        self.extract_entities = extract_entities
    
    def extract(self, content: str, existing_metadata: Optional[Dict] = None) -> ExtractedMetadata:
        """
        Extract metadata from document content.
        
        Args:
            content: Document text content
            existing_metadata: Pre-existing metadata to merge
            
        Returns:
            ExtractedMetadata object
        """
        metadata = ExtractedMetadata()
        
        # Merge existing metadata
        if existing_metadata:
            metadata.title = existing_metadata.get("title", "")
            metadata.description = existing_metadata.get("description", "")
        
        # Extract headings
        metadata.headings = self._extract_headings(content)
        
        # Use first heading as title if not set
        if not metadata.title and metadata.headings:
            metadata.title = metadata.headings[0]
        
        # Generate description from first paragraph
        if not metadata.description:
            metadata.description = self._extract_description(content)
        
        # Extract URLs
        metadata.urls = list(set(self.URL_PATTERN.findall(content)))
        
        # Extract emails
        metadata.emails = list(set(self.EMAIL_PATTERN.findall(content)))
        
        # Extract dates
        metadata.dates = self._extract_dates(content)
        
        # Extract code references
        metadata.code_references = self.CODE_REF_PATTERN.findall(content)[:20]
        
        # Extract keywords
        metadata.keywords = self._extract_keywords(content)
        
        # Extract entities if enabled
        if self.extract_entities:
            metadata.entities = self._extract_entities(content)
        
        return metadata
    
    def _extract_headings(self, content: str) -> List[str]:
        """Extract markdown headings."""
        matches = self.HEADING_PATTERN.findall(content)
        return [h.strip() for h in matches[:10]]  # Limit to 10 headings
    
    def _extract_description(self, content: str) -> str:
        """Extract first meaningful paragraph as description."""
        # Remove headings
        text = re.sub(r'^#{1,6}\s+.+$', '', content, flags=re.MULTILINE)
        
        # Split into paragraphs
        paragraphs = re.split(r'\n\s*\n', text)
        
        for para in paragraphs:
            para = para.strip()
            # Skip empty or very short paragraphs
            if len(para) > 50:
                # Truncate to 200 chars
                if len(para) > 200:
                    para = para[:197] + "..."
                return para
        
        return ""
    
    def _extract_dates(self, content: str) -> List[str]:
        """Extract date strings from content."""
        dates = []
        for pattern in self.DATE_PATTERNS:
            matches = pattern.findall(content)
            dates.extend(matches)
        return list(set(dates))[:5]  # Limit to 5 dates
    
    def _extract_keywords(self, content: str) -> List[str]:
        """Extract relevant keywords from content."""
        content_lower = content.lower()
        
        # Find matching tech terms
        keywords = []
        for term in self.TECH_TERMS:
            if term in content_lower:
                keywords.append(term)
        
        # Extract capitalized phrases (potential proper nouns/terms)
        cap_pattern = re.compile(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b')
        caps = cap_pattern.findall(content)
        
        # Filter and add unique capitalized terms
        for cap in caps[:20]:
            cap_lower = cap.lower()
            if (
                cap_lower not in keywords 
                and len(cap) > 3 
                and cap not in {"The", "This", "That", "These", "Those", "Here", "There"}
            ):
                keywords.append(cap)
        
        return list(set(keywords))[:15]  # Limit to 15 keywords
    
    def _extract_entities(self, content: str) -> Dict[str, List[str]]:
        """
        Simple entity extraction using patterns.
        For production, consider using spaCy or similar NER.
        """
        entities = {
            "organizations": [],
            "technologies": [],
            "people": [],
        }
        
        # Technology patterns (languages, frameworks, tools)
        tech_pattern = re.compile(
            r'\b(Python|JavaScript|TypeScript|Java|Rust|Go|Ruby|'
            r'React|Vue|Angular|Node\.js|FastAPI|Django|Flask|'
            r'Docker|Kubernetes|AWS|Azure|GCP|'
            r'MongoDB|PostgreSQL|MySQL|Redis|Elasticsearch|'
            r'TensorFlow|PyTorch|OpenAI|GPT-\d+|BERT|LLaMA)\b',
            re.IGNORECASE
        )
        
        tech_matches = tech_pattern.findall(content)
        entities["technologies"] = list(set(tech_matches))[:10]
        
        # Organization patterns (Inc, Corp, LLC, etc.)
        org_pattern = re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Inc|Corp|LLC|Ltd|Company|Co)\.?)\b')
        org_matches = org_pattern.findall(content)
        entities["organizations"] = list(set(org_matches))[:5]
        
        return entities
    
    def enrich_chunk_metadata(
        self,
        chunk_content: str,
        document_metadata: ExtractedMetadata,
    ) -> Dict[str, Any]:
        """
        Create enriched metadata for a chunk based on its content
        and the parent document's metadata.
        """
        chunk_meta = {
            "document_title": document_metadata.title,
            "document_keywords": document_metadata.keywords[:5],
        }
        
        # Extract chunk-specific keywords
        chunk_keywords = self._extract_keywords(chunk_content)
        chunk_meta["chunk_keywords"] = chunk_keywords[:5]
        
        # Check for code references in chunk
        code_refs = self.CODE_REF_PATTERN.findall(chunk_content)
        if code_refs:
            chunk_meta["code_references"] = code_refs[:5]
        
        # Check for URLs in chunk
        urls = self.URL_PATTERN.findall(chunk_content)
        if urls:
            chunk_meta["urls"] = urls[:3]
        
        return chunk_meta
