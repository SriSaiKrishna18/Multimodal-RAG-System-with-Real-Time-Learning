"""
Comprehensive RAG Evaluation Framework.
Provides tools for evaluating retrieval quality, answer generation,
and conducting ablation studies.
"""

import json
import time
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib

from .metrics import (
    RetrievalMetrics,
    AnswerQualityMetrics,
    calculate_all_retrieval_metrics,
    aggregate_retrieval_metrics,
)


@dataclass
class EvaluationSample:
    """A single evaluation sample with query and ground truth."""
    query: str
    relevant_chunk_ids: List[str]
    ground_truth_answer: Optional[str] = None
    difficulty: str = "medium"  # easy, medium, hard
    category: str = "general"  # factual, comparison, procedural, etc.
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class EvaluationResult:
    """Result of evaluating a single sample."""
    sample: EvaluationSample
    retrieved_ids: List[str]
    generated_answer: str
    retrieval_metrics: RetrievalMetrics
    answer_metrics: Optional[AnswerQualityMetrics] = None
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            "query": self.sample.query,
            "difficulty": self.sample.difficulty,
            "retrieval_metrics": self.retrieval_metrics.to_dict(),
            "answer_metrics": self.answer_metrics.to_dict() if self.answer_metrics else None,
            "retrieval_time_ms": self.retrieval_time_ms,
            "generation_time_ms": self.generation_time_ms,
        }


@dataclass
class EvaluationReport:
    """Complete evaluation report."""
    total_samples: int
    aggregated_retrieval: RetrievalMetrics
    aggregated_answer: Optional[AnswerQualityMetrics]
    avg_retrieval_time_ms: float
    avg_generation_time_ms: float
    results_by_difficulty: Dict[str, RetrievalMetrics]
    results_by_category: Dict[str, RetrievalMetrics]
    individual_results: List[EvaluationResult]
    
    def to_dict(self) -> Dict:
        return {
            "summary": {
                "total_samples": self.total_samples,
                "retrieval_metrics": self.aggregated_retrieval.to_dict(),
                "answer_metrics": self.aggregated_answer.to_dict() if self.aggregated_answer else None,
                "avg_retrieval_time_ms": round(self.avg_retrieval_time_ms, 2),
                "avg_generation_time_ms": round(self.avg_generation_time_ms, 2),
            },
            "by_difficulty": {k: v.to_dict() for k, v in self.results_by_difficulty.items()},
            "by_category": {k: v.to_dict() for k, v in self.results_by_category.items()},
        }
    
    def to_markdown(self) -> str:
        """Generate markdown report."""
        lines = [
            "# RAG System Evaluation Report",
            "",
            "## Summary",
            f"- **Total Samples**: {self.total_samples}",
            f"- **Average Retrieval Time**: {self.avg_retrieval_time_ms:.2f}ms",
            f"- **Average Generation Time**: {self.avg_generation_time_ms:.2f}ms",
            "",
            "## Retrieval Metrics",
            "| Metric | Score |",
            "|--------|-------|",
        ]
        
        metrics = self.aggregated_retrieval.to_dict()
        for key, value in metrics.items():
            lines.append(f"| {key} | {value:.4f} |")
        
        if self.aggregated_answer:
            lines.extend([
                "",
                "## Answer Quality Metrics",
                "| Metric | Score (1-5) |",
                "|--------|-------------|",
            ])
            for key, value in self.aggregated_answer.to_dict().items():
                lines.append(f"| {key.title()} | {value:.2f} |")
        
        lines.extend([
            "",
            "## Results by Difficulty",
            "",
        ])
        for difficulty, metrics in self.results_by_difficulty.items():
            lines.append(f"### {difficulty.title()}")
            lines.append(f"- NDCG@5: {metrics.ndcg_at_k.get(5, 0):.4f}")
            lines.append(f"- MRR: {metrics.mrr:.4f}")
            lines.append(f"- Recall@5: {metrics.recall_at_k.get(5, 0):.4f}")
            lines.append("")
        
        return "\n".join(lines)


class RAGEvaluator:
    """
    Comprehensive evaluation framework for RAG systems.
    
    Features:
    - Standard IR metrics (NDCG, MRR, Recall@K)
    - Answer quality evaluation (LLM-as-judge)
    - Ablation studies
    - Baseline comparisons
    - Synthetic dataset generation
    """
    
    def __init__(
        self,
        retriever=None,
        llm_client=None,
        context_builder=None,
    ):
        self.retriever = retriever
        self.llm_client = llm_client
        self.context_builder = context_builder
        self._results_cache: Dict[str, EvaluationResult] = {}
    
    def create_synthetic_dataset(
        self,
        documents: List[Dict],
        questions_per_doc: int = 5,
    ) -> List[EvaluationSample]:
        """
        Generate synthetic Q&A pairs from documents using LLM.
        
        Args:
            documents: List of document dicts with 'content' and 'chunk_ids'
            questions_per_doc: Number of questions to generate per document
            
        Returns:
            List of EvaluationSample objects
        """
        samples = []
        
        for doc in documents:
            content = doc.get("content", "")[:2000]  # Limit content length
            chunk_ids = doc.get("chunk_ids", [])
            
            prompt = f"""Based on this document content, generate {questions_per_doc} diverse questions.

DOCUMENT:
{content}

Generate questions that:
1. Can be answered from the document content
2. Vary in difficulty (easy, medium, hard)
3. Include different types: factual, procedural, comparison
4. Require understanding, not just keyword matching

Output as JSON array:
[
  {{"question": "...", "answer": "...", "difficulty": "easy|medium|hard", "category": "factual|procedural|comparison|analytical"}}
]

JSON:"""
            
            try:
                if self.llm_client:
                    import asyncio
                    response = asyncio.get_event_loop().run_until_complete(
                        self.llm_client.generate(prompt, max_tokens=1000)
                    )
                    
                    # Parse JSON response
                    qa_pairs = json.loads(response)
                    
                    for qa in qa_pairs:
                        samples.append(EvaluationSample(
                            query=qa["question"],
                            relevant_chunk_ids=chunk_ids,
                            ground_truth_answer=qa.get("answer"),
                            difficulty=qa.get("difficulty", "medium"),
                            category=qa.get("category", "general"),
                        ))
            except Exception as e:
                print(f"Error generating questions: {e}")
                continue
        
        return samples
    
    def evaluate_retrieval(
        self,
        samples: List[EvaluationSample],
        top_k: int = 10,
    ) -> List[Tuple[EvaluationSample, RetrievalMetrics]]:
        """
        Evaluate retrieval quality on a set of samples.
        
        Returns list of (sample, metrics) tuples.
        """
        results = []
        
        for sample in samples:
            if not self.retriever:
                continue
            
            start = time.time()
            response = self.retriever.retrieve(query=sample.query, top_k=top_k)
            retrieval_time = (time.time() - start) * 1000
            
            # Extract retrieved IDs
            retrieved_ids = [r.chunk_id for r in response.results]
            relevant_ids = set(sample.relevant_chunk_ids)
            
            # Calculate metrics
            metrics = calculate_all_retrieval_metrics(retrieved_ids, relevant_ids)
            
            results.append((sample, metrics, retrieval_time))
        
        return results
    
    def evaluate_answers(
        self,
        query: str,
        generated_answer: str,
        ground_truth: Optional[str] = None,
        sources: Optional[List[str]] = None,
    ) -> AnswerQualityMetrics:
        """
        Evaluate answer quality using LLM-as-judge.
        """
        if not self.llm_client:
            return AnswerQualityMetrics()
        
        judge_prompt = f"""Evaluate this RAG system response on a 1-5 scale.

QUESTION: {query}

GENERATED ANSWER: {generated_answer}

{f"REFERENCE ANSWER: {ground_truth}" if ground_truth else ""}

Rate each dimension:
1. Relevance (1-5): Does the answer address the question?
2. Completeness (1-5): Does it cover all important points?
3. Accuracy (1-5): Is it factually correct?
4. Citation Quality (1-5): Are sources properly cited and relevant?
5. Fluency (1-5): Is the language clear and natural?

Respond in JSON:
{{"relevance": X, "completeness": X, "accuracy": X, "citation_quality": X, "fluency": X}}

JSON:"""
        
        try:
            import asyncio
            response = asyncio.get_event_loop().run_until_complete(
                self.llm_client.generate(judge_prompt, max_tokens=200)
            )
            
            scores = json.loads(response)
            
            return AnswerQualityMetrics(
                relevance=scores.get("relevance", 0),
                completeness=scores.get("completeness", 0),
                accuracy=scores.get("accuracy", 0),
                citation_quality=scores.get("citation_quality", 0),
                fluency=scores.get("fluency", 0),
                overall=(scores.get("relevance", 0) + scores.get("completeness", 0) + 
                        scores.get("accuracy", 0) + scores.get("citation_quality", 0) +
                        scores.get("fluency", 0)) / 5
            )
        except Exception as e:
            print(f"Answer evaluation error: {e}")
            return AnswerQualityMetrics()
    
    def run_full_evaluation(
        self,
        samples: List[EvaluationSample],
        evaluate_answers: bool = True,
    ) -> EvaluationReport:
        """
        Run complete evaluation on a test set.
        """
        individual_results = []
        retrieval_times = []
        generation_times = []
        
        for sample in samples:
            # Retrieval
            retrieval_start = time.time()
            if self.retriever:
                response = self.retriever.retrieve(query=sample.query, top_k=10)
                retrieved_ids = [r.chunk_id for r in response.results]
            else:
                retrieved_ids = []
            retrieval_time = (time.time() - retrieval_start) * 1000
            retrieval_times.append(retrieval_time)
            
            # Calculate retrieval metrics
            retrieval_metrics = calculate_all_retrieval_metrics(
                retrieved_ids, set(sample.relevant_chunk_ids)
            )
            
            # Generation
            generated_answer = ""
            answer_metrics = None
            generation_time = 0.0
            
            if self.llm_client and self.context_builder:
                gen_start = time.time()
                
                try:
                    # Build context
                    if self.retriever:
                        context = self.context_builder.build_context(response.results)
                        prompt = self.context_builder.format_for_prompt(context, sample.query)
                        
                        import asyncio
                        generated_answer = asyncio.get_event_loop().run_until_complete(
                            self.llm_client.generate(prompt)
                        )
                except Exception as e:
                    generated_answer = f"Error: {e}"
                
                generation_time = (time.time() - gen_start) * 1000
                generation_times.append(generation_time)
                
                # Evaluate answer quality
                if evaluate_answers and generated_answer:
                    answer_metrics = self.evaluate_answers(
                        query=sample.query,
                        generated_answer=generated_answer,
                        ground_truth=sample.ground_truth_answer,
                    )
            
            result = EvaluationResult(
                sample=sample,
                retrieved_ids=retrieved_ids,
                generated_answer=generated_answer,
                retrieval_metrics=retrieval_metrics,
                answer_metrics=answer_metrics,
                retrieval_time_ms=retrieval_time,
                generation_time_ms=generation_time,
            )
            individual_results.append(result)
        
        # Aggregate results
        all_retrieval_metrics = [r.retrieval_metrics for r in individual_results]
        aggregated_retrieval = aggregate_retrieval_metrics(all_retrieval_metrics)
        
        # Aggregate by difficulty
        by_difficulty = {}
        for difficulty in ["easy", "medium", "hard"]:
            diff_metrics = [r.retrieval_metrics for r in individual_results 
                           if r.sample.difficulty == difficulty]
            if diff_metrics:
                by_difficulty[difficulty] = aggregate_retrieval_metrics(diff_metrics)
        
        # Aggregate by category
        by_category = {}
        categories = set(r.sample.category for r in individual_results)
        for category in categories:
            cat_metrics = [r.retrieval_metrics for r in individual_results 
                          if r.sample.category == category]
            if cat_metrics:
                by_category[category] = aggregate_retrieval_metrics(cat_metrics)
        
        # Aggregate answer metrics
        answer_metrics_list = [r.answer_metrics for r in individual_results if r.answer_metrics]
        aggregated_answer = None
        if answer_metrics_list:
            aggregated_answer = AnswerQualityMetrics(
                relevance=sum(m.relevance for m in answer_metrics_list) / len(answer_metrics_list),
                completeness=sum(m.completeness for m in answer_metrics_list) / len(answer_metrics_list),
                accuracy=sum(m.accuracy for m in answer_metrics_list) / len(answer_metrics_list),
                citation_quality=sum(m.citation_quality for m in answer_metrics_list) / len(answer_metrics_list),
                fluency=sum(m.fluency for m in answer_metrics_list) / len(answer_metrics_list),
                overall=sum(m.overall for m in answer_metrics_list) / len(answer_metrics_list),
            )
        
        return EvaluationReport(
            total_samples=len(samples),
            aggregated_retrieval=aggregated_retrieval,
            aggregated_answer=aggregated_answer,
            avg_retrieval_time_ms=sum(retrieval_times) / len(retrieval_times) if retrieval_times else 0,
            avg_generation_time_ms=sum(generation_times) / len(generation_times) if generation_times else 0,
            results_by_difficulty=by_difficulty,
            results_by_category=by_category,
            individual_results=individual_results,
        )
    
    def ablation_study(
        self,
        samples: List[EvaluationSample],
        configurations: Dict[str, Dict],
    ) -> Dict[str, RetrievalMetrics]:
        """
        Run ablation study with different system configurations.
        
        Args:
            samples: Test samples
            configurations: Dict of config_name -> config_dict
                e.g., {"dense_only": {"use_sparse": False}, ...}
                
        Returns:
            Dict of config_name -> aggregated metrics
        """
        results = {}
        
        for config_name, config in configurations.items():
            print(f"Running ablation: {config_name}")
            
            # Apply configuration (if retriever supports it)
            if self.retriever and hasattr(self.retriever, 'configure'):
                self.retriever.configure(config)
            
            # Evaluate
            retrieval_results = self.evaluate_retrieval(samples)
            metrics_list = [m for _, m, _ in retrieval_results]
            results[config_name] = aggregate_retrieval_metrics(metrics_list)
        
        return results
    
    def save_report(self, report: EvaluationReport, output_path: str):
        """Save evaluation report to file."""
        path = Path(output_path)
        
        # Save markdown
        md_path = path.with_suffix(".md")
        with open(md_path, "w") as f:
            f.write(report.to_markdown())
        
        # Save JSON
        json_path = path.with_suffix(".json")
        with open(json_path, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        
        print(f"Report saved to {md_path} and {json_path}")
