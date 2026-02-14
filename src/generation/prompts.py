"""
RAG Prompts and Templates.
Centralized prompt management for consistent LLM interactions.
"""

from typing import Optional, List, Dict, Any


class RAGPrompts:
    """Collection of prompts for RAG system."""
    
    # System prompt for RAG responses - Optimized for comprehensive, structured answers
    SYSTEM_PROMPT = """You are an expert document analyst. Provide comprehensive, well-structured answers.

FORMAT EVERY RESPONSE USING THIS STRUCTURE:

## 📄 Summary
2-3 sentence executive summary of the answer.

## 🔑 Key Points
• Bullet point 1
• Bullet point 2  
• Bullet point 3

## 📋 Detailed Analysis
Provide in-depth explanation with markdown headers (###) for subsections.

CRITICAL RULES:
1. Always state author names, dates, and titles when asked
2. Use markdown formatting: **bold**, *italic*, headers, bullets
3. Cite sources as [Source N] inline
4. Be comprehensive - give COMPLETE answers, not brief summaries
5. If asked to explain concepts, define them clearly with examples"""

    # Template for standard RAG query - Optimized for quality
    RAG_QUERY_TEMPLATE = """Answer the question using ONLY the context below.

CONTEXT:
{context}

QUESTION: {query}

RESPONSE REQUIREMENTS:
1. Start with a clear summary
2. Use bullet points for key findings
3. Include ALL relevant details from the context
4. Cite sources as [Source N]
5. If context mentions author/date, STATE IT CLEARLY
6. Format with markdown headers and bullets

YOUR COMPREHENSIVE ANSWER:"""

    # Template for follow-up questions
    FOLLOWUP_TEMPLATE = """Previous conversation:
{conversation_history}

Current question: {query}

Context for answering:
{context}

Please continue the conversation naturally while:
1. Referencing the context when relevant
2. Maintaining consistency with previous answers
3. Citing sources for new information"""

    # Template for summarization
    SUMMARIZE_TEMPLATE = """Summarize the following content in a clear and concise manner:

{content}

Provide:
1. A brief (2-3 sentence) summary
2. Key points (bullet list)
3. Any important caveats or limitations"""

    # Template for comparison queries
    COMPARISON_TEMPLATE = """Compare the following items based on the provided context:

Items to compare: {items}

Context:
{context}

Provide a structured comparison covering:
1. Key similarities
2. Key differences
3. Recommendations (if applicable)
4. Source citations"""

    # Template for code explanation
    CODE_EXPLANATION_TEMPLATE = """Explain the following code based on the context provided:

Context:
{context}

Question: {query}

Provide:
1. A high-level explanation
2. Step-by-step breakdown if complex
3. Any relevant best practices or caveats
4. Source citations for referenced documentation"""

    # Template for troubleshooting
    TROUBLESHOOTING_TEMPLATE = """Help troubleshoot the following issue:

Problem: {query}

Relevant documentation:
{context}

Provide:
1. Likely causes of the issue
2. Step-by-step solution
3. Prevention tips for the future
4. Source citations"""

    @classmethod
    def get_system_prompt(cls, custom_instructions: Optional[str] = None) -> str:
        """Get system prompt with optional custom instructions."""
        if custom_instructions:
            return f"{cls.SYSTEM_PROMPT}\n\nAdditional instructions:\n{custom_instructions}"
        return cls.SYSTEM_PROMPT
    
    @classmethod
    def format_rag_prompt(
        cls,
        query: str,
        context: str,
        intent: Optional[str] = None,
    ) -> str:
        """
        Format a RAG prompt based on query intent.
        
        Args:
            query: User query
            context: Retrieved context
            intent: Query intent (factual, procedural, etc.)
            
        Returns:
            Formatted prompt string
        """
        if intent == "troubleshooting":
            return cls.TROUBLESHOOTING_TEMPLATE.format(query=query, context=context)
        elif intent == "code":
            return cls.CODE_EXPLANATION_TEMPLATE.format(query=query, context=context)
        elif intent == "comparative":
            # Extract items from query for comparison
            items = query  # Could be enhanced with NLP
            return cls.COMPARISON_TEMPLATE.format(items=items, context=context)
        else:
            return cls.RAG_QUERY_TEMPLATE.format(query=query, context=context)
    
    @classmethod
    def format_followup_prompt(
        cls,
        query: str,
        context: str,
        conversation_history: List[Dict[str, str]],
    ) -> str:
        """Format a follow-up question prompt."""
        history_str = "\n".join([
            f"{msg['role'].upper()}: {msg['content']}"
            for msg in conversation_history[-4:]  # Last 2 exchanges
        ])
        
        return cls.FOLLOWUP_TEMPLATE.format(
            conversation_history=history_str,
            query=query,
            context=context,
        )
    
    @classmethod
    def format_no_context_response(cls, query: str) -> str:
        """Format a response when no relevant context is found."""
        return f"""I couldn't find relevant information in the knowledge base to answer your question: "{query}"

This could mean:
1. The topic isn't covered in the current documents
2. The question needs to be rephrased
3. More specific details would help narrow the search

Would you like to:
- Rephrase your question?
- Ask about a related topic?
- Upload relevant documents?"""

    @classmethod
    def get_citation_instruction(cls) -> str:
        """Get citation formatting instructions."""
        return """When citing sources, use this format:
- Inline citations: [Source 1], [Source 2]
- Multiple sources: [Source 1, 2]
- Quote format: "quoted text" [Source N]

Always cite the most relevant source for each fact or claim."""
