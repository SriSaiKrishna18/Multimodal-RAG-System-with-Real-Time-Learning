"""
Hallucination Detection Module.
Verifies LLM answers against source documents to detect unsupported claims.
"""

from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import re
import logging

from ..config import settings

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    """Result of hallucination verification."""
    claim: str
    is_supported: bool
    confidence: float
    supporting_source: Optional[str] = None
    source_index: Optional[int] = None


@dataclass
class HallucinationReport:
    """Complete hallucination analysis report."""
    answer: str
    claims_verified: int
    claims_supported: int
    claims_unsupported: int
    overall_confidence: float
    verification_results: List[VerificationResult]
    flagged_claims: List[str]


class HallucinationDetector:
    """
    Detects potential hallucinations by verifying answer claims against sources.
    
    Methods:
    1. Keyword Grounding: Verify key facts (names, numbers, dates) appear in sources
    2. Claim Extraction: Split answer into verifiable claims
    3. NLI-based Verification: Use NLI model to check entailment (if available)
    """
    
    def __init__(
        self,
        threshold: float = None,
        use_nli: bool = True,
    ):
        self.threshold = threshold or settings.hallucination_threshold
        self.use_nli = use_nli
        self._nli_model = None
        self._nli_available = None
    
    def _load_nli_model(self) -> bool:
        """Lazy load NLI model for entailment checking."""
        if self._nli_model is not None:
            return True
        
        if self._nli_available is False:
            return False
        
        try:
            from transformers import pipeline
            
            logger.info("Loading NLI model for hallucination detection...")
            self._nli_model = pipeline(
                "text-classification",
                model="microsoft/deberta-v3-base-mnli-fever-anli",
                device=-1,  # CPU
            )
            self._nli_available = True
            logger.info("NLI model loaded successfully")
            return True
            
        except ImportError:
            logger.warning("transformers not installed for NLI-based verification")
            self._nli_available = False
            return False
        except Exception as e:
            logger.warning(f"Failed to load NLI model: {e}")
            self._nli_available = False
            return False
    
    def extract_claims(self, answer: str) -> List[str]:
        """Extract verifiable claims from an answer."""
        claims = []
        
        # Split by sentences
        sentences = re.split(r'(?<=[.!?])\s+', answer)
        
        for sentence in sentences:
            sentence = sentence.strip()
            
            # Skip short sentences or non-claims
            if len(sentence) < 20:
                continue
            
            # Skip questions and meta-commentary
            if sentence.endswith('?'):
                continue
            if any(skip in sentence.lower() for skip in [
                "based on", "according to", "source", "context",
                "i don't", "i cannot", "not mentioned"
            ]):
                continue
            
            claims.append(sentence)
        
        return claims
    
    def extract_key_facts(self, text: str) -> List[Tuple[str, str]]:
        """Extract key facts (names, numbers, dates) from text."""
        facts = []
        
        # Numbers with context
        number_pattern = r'(\d+(?:\.\d+)?(?:\s*%|\s*[a-zA-Z]+)?)'
        for match in re.finditer(number_pattern, text):
            facts.append(("number", match.group(1)))
        
        # Dates
        date_patterns = [
            r'\b\d{4}\b',  # Year
            r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
            r'\b\d{1,2}/\d{1,2}/\d{2,4}\b',
        ]
        for pattern in date_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                facts.append(("date", match.group(0)))
        
        # Proper nouns (capitalized words not at sentence start)
        words = text.split()
        for i, word in enumerate(words):
            if i > 0 and word[0].isupper() and len(word) > 2:
                clean_word = re.sub(r'[^\w]', '', word)
                if clean_word:
                    facts.append(("name", clean_word))
        
        return facts
    
    def verify_claim_keyword(
        self,
        claim: str,
        sources: List[str],
    ) -> VerificationResult:
        """Verify a claim using keyword grounding."""
        facts = self.extract_key_facts(claim)
        
        if not facts:
            # No verifiable facts, assume supported
            return VerificationResult(
                claim=claim,
                is_supported=True,
                confidence=0.5,
            )
        
        # Check each fact against sources
        facts_found = 0
        best_source = None
        best_source_idx = None
        
        for i, source in enumerate(sources):
            source_lower = source.lower()
            matches_in_source = 0
            
            for fact_type, fact_value in facts:
                if fact_value.lower() in source_lower:
                    matches_in_source += 1
            
            if matches_in_source > facts_found:
                facts_found = matches_in_source
                best_source = source
                best_source_idx = i + 1
        
        confidence = facts_found / len(facts) if facts else 0.5
        is_supported = confidence >= self.threshold
        
        return VerificationResult(
            claim=claim,
            is_supported=is_supported,
            confidence=confidence,
            supporting_source=best_source[:200] if best_source else None,
            source_index=best_source_idx,
        )
    
    def verify_claim_nli(
        self,
        claim: str,
        sources: List[str],
    ) -> VerificationResult:
        """Verify a claim using NLI entailment."""
        if not self._load_nli_model():
            return self.verify_claim_keyword(claim, sources)
        
        best_confidence = 0.0
        best_source = None
        best_source_idx = None
        
        for i, source in enumerate(sources):
            # Truncate source for NLI model
            source_truncated = source[:500]
            
            try:
                result = self._nli_model(
                    f"{source_truncated} [SEP] {claim}",
                    truncation=True,
                )
                
                # Look for entailment label
                for r in result:
                    if "entail" in r["label"].lower():
                        if r["score"] > best_confidence:
                            best_confidence = r["score"]
                            best_source = source
                            best_source_idx = i + 1
                        break
                        
            except Exception as e:
                logger.debug(f"NLI verification failed: {e}")
                continue
        
        is_supported = best_confidence >= self.threshold
        
        return VerificationResult(
            claim=claim,
            is_supported=is_supported,
            confidence=best_confidence,
            supporting_source=best_source[:200] if best_source else None,
            source_index=best_source_idx,
        )
    
    def verify_answer(
        self,
        answer: str,
        sources: List[str],
        use_nli: bool = None,
    ) -> HallucinationReport:
        """
        Verify an entire answer against source documents.
        
        Args:
            answer: The LLM-generated answer
            sources: List of source document texts
            use_nli: Whether to use NLI verification (default: self.use_nli)
            
        Returns:
            HallucinationReport with verification results
        """
        use_nli = use_nli if use_nli is not None else self.use_nli
        
        claims = self.extract_claims(answer)
        
        if not claims:
            return HallucinationReport(
                answer=answer,
                claims_verified=0,
                claims_supported=0,
                claims_unsupported=0,
                overall_confidence=1.0,
                verification_results=[],
                flagged_claims=[],
            )
        
        results = []
        for claim in claims:
            if use_nli and self._nli_available is not False:
                result = self.verify_claim_nli(claim, sources)
            else:
                result = self.verify_claim_keyword(claim, sources)
            results.append(result)
        
        supported = sum(1 for r in results if r.is_supported)
        unsupported = len(results) - supported
        overall_confidence = sum(r.confidence for r in results) / len(results)
        
        flagged = [r.claim for r in results if not r.is_supported]
        
        return HallucinationReport(
            answer=answer,
            claims_verified=len(results),
            claims_supported=supported,
            claims_unsupported=unsupported,
            overall_confidence=overall_confidence,
            verification_results=results,
            flagged_claims=flagged,
        )


# Singleton instance
_hallucination_detector: Optional[HallucinationDetector] = None


def get_hallucination_detector() -> HallucinationDetector:
    """Get or create the hallucination detector instance."""
    global _hallucination_detector
    if _hallucination_detector is None:
        _hallucination_detector = HallucinationDetector()
    return _hallucination_detector
