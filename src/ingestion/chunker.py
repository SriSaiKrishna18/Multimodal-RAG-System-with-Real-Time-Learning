"""
Text Chunking Strategies for RAG.
Implements semantic chunking with configurable overlap and code-aware splitting.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Literal
from enum import Enum


class ChunkingStrategy(str, Enum):
    """Available chunking strategies."""
    FIXED = "fixed"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"
    SEMANTIC = "semantic"
    CODE = "code"


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    
    id: str
    content: str
    document_id: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)
    
    @property
    def token_estimate(self) -> int:
        """Rough token count estimate (4 chars per token)."""
        return len(self.content) // 4


class TextChunker:
    """
    Intelligent text chunker with multiple strategies.
    Supports overlap and maintains context between chunks.
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        
        # Sentence ending patterns
        self._sentence_pattern = re.compile(r'(?<=[.!?])\s+')
        
        # Code block patterns
        self._code_patterns = {
            "python": re.compile(r'^(class |def |async def |\s*@)', re.MULTILINE),
            "javascript": re.compile(r'^(function |class |const |let |var |export )', re.MULTILINE),
            "generic": re.compile(r'^(\s*)(function|class|def|public|private|protected)\s', re.MULTILINE),
        }
    
    def chunk(
        self,
        text: str,
        document_id: str,
        file_type: str = "text",
        language: Optional[str] = None,
    ) -> List[Chunk]:
        """
        Split text into chunks using the configured strategy.
        
        Args:
            text: The text to chunk
            document_id: ID of the source document
            file_type: Type of file (text, code, markdown)
            language: Programming language for code files
            
        Returns:
            List of Chunk objects
        """
        if not text.strip():
            return []
        
        # Select strategy based on file type
        if file_type == "code":
            return self._chunk_code(text, document_id, language)
        elif self.strategy == ChunkingStrategy.SENTENCE:
            return self._chunk_by_sentence(text, document_id)
        elif self.strategy == ChunkingStrategy.PARAGRAPH:
            return self._chunk_by_paragraph(text, document_id)
        elif self.strategy == ChunkingStrategy.SEMANTIC:
            return self._chunk_semantic(text, document_id)
        else:
            return self._chunk_fixed(text, document_id)
    
    def _chunk_fixed(self, text: str, document_id: str) -> List[Chunk]:
        """Simple fixed-size chunking with overlap."""
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at a word boundary
            if end < len(text):
                # Look for last space before end
                last_space = text.rfind(" ", start, end)
                if last_space > start:
                    end = last_space
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunks.append(Chunk(
                    id=f"{document_id}_chunk_{chunk_index}",
                    content=chunk_text,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    start_char=start,
                    end_char=end,
                ))
                chunk_index += 1
            
            # Move forward with overlap
            start = end - self.chunk_overlap
            if start <= chunks[-1].start_char if chunks else 0:
                start = end  # Prevent infinite loop
        
        return chunks
    
    def _chunk_by_sentence(self, text: str, document_id: str) -> List[Chunk]:
        """Chunk by sentences, respecting chunk size limits."""
        sentences = self._sentence_pattern.split(text)
        chunks = []
        current_chunk = []
        current_length = 0
        chunk_index = 0
        start_char = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = " ".join(current_chunk)
                chunks.append(Chunk(
                    id=f"{document_id}_chunk_{chunk_index}",
                    content=chunk_text,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    start_char=start_char,
                    end_char=start_char + len(chunk_text),
                ))
                chunk_index += 1
                
                # Start new chunk with overlap
                overlap_sentences = []
                overlap_length = 0
                for s in reversed(current_chunk):
                    if overlap_length + len(s) <= self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_length += len(s)
                    else:
                        break
                
                current_chunk = overlap_sentences
                current_length = overlap_length
                start_char += len(chunk_text) - overlap_length
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append(Chunk(
                id=f"{document_id}_chunk_{chunk_index}",
                content=chunk_text,
                document_id=document_id,
                chunk_index=chunk_index,
                start_char=start_char,
                end_char=start_char + len(chunk_text),
            ))
        
        return chunks
    
    def _chunk_by_paragraph(self, text: str, document_id: str) -> List[Chunk]:
        """Chunk by paragraphs (double newlines)."""
        paragraphs = re.split(r'\n\s*\n', text)
        chunks = []
        current_chunk = []
        current_length = 0
        chunk_index = 0
        start_char = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_length = len(para)
            
            if current_length + para_length > self.chunk_size and current_chunk:
                chunk_text = "\n\n".join(current_chunk)
                chunks.append(Chunk(
                    id=f"{document_id}_chunk_{chunk_index}",
                    content=chunk_text,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    start_char=start_char,
                    end_char=start_char + len(chunk_text),
                ))
                chunk_index += 1
                
                current_chunk = []
                current_length = 0
                start_char += len(chunk_text) + 2
            
            current_chunk.append(para)
            current_length += para_length
        
        if current_chunk:
            chunk_text = "\n\n".join(current_chunk)
            chunks.append(Chunk(
                id=f"{document_id}_chunk_{chunk_index}",
                content=chunk_text,
                document_id=document_id,
                chunk_index=chunk_index,
                start_char=start_char,
                end_char=start_char + len(chunk_text),
            ))
        
        return chunks
    
    def _chunk_semantic(self, text: str, document_id: str) -> List[Chunk]:
        """
        Semantic chunking that respects document structure.
        Combines sentence and paragraph awareness.
        """
        # First split by section headers (markdown-style)
        sections = re.split(r'\n(#{1,6}\s+.+)\n', text)
        
        chunks = []
        chunk_index = 0
        current_pos = 0
        
        for i, section in enumerate(sections):
            section = section.strip()
            if not section:
                continue
            
            # If this is a header, prepend it to the next section
            if section.startswith('#') and i + 1 < len(sections):
                continue
            
            # Get the header if available
            header = ""
            if i > 0 and sections[i-1].strip().startswith('#'):
                header = sections[i-1].strip() + "\n\n"
            
            section_text = header + section
            
            # If section is small enough, keep it as one chunk
            if len(section_text) <= self.chunk_size:
                chunks.append(Chunk(
                    id=f"{document_id}_chunk_{chunk_index}",
                    content=section_text,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    start_char=current_pos,
                    end_char=current_pos + len(section_text),
                ))
                chunk_index += 1
            else:
                # Split large sections by paragraph
                sub_chunks = self._chunk_by_paragraph(section_text, document_id)
                for sub_chunk in sub_chunks:
                    sub_chunk.id = f"{document_id}_chunk_{chunk_index}"
                    sub_chunk.chunk_index = chunk_index
                    sub_chunk.start_char += current_pos
                    sub_chunk.end_char += current_pos
                    chunks.append(sub_chunk)
                    chunk_index += 1
            
            current_pos += len(section_text) + 1
        
        # If no sections found, fall back to paragraph chunking
        if not chunks:
            return self._chunk_by_paragraph(text, document_id)
        
        return chunks
    
    def _chunk_code(
        self, 
        text: str, 
        document_id: str,
        language: Optional[str] = None
    ) -> List[Chunk]:
        """
        Code-aware chunking that respects function/class boundaries.
        """
        pattern = self._code_patterns.get(
            language, 
            self._code_patterns["generic"]
        )
        
        # Find all function/class definitions
        matches = list(pattern.finditer(text))
        
        if not matches:
            # No code structure found, use fixed chunking
            return self._chunk_fixed(text, document_id)
        
        chunks = []
        chunk_index = 0
        
        for i, match in enumerate(matches):
            start = match.start()
            
            # Find end of this block (start of next or end of file)
            if i + 1 < len(matches):
                end = matches[i + 1].start()
            else:
                end = len(text)
            
            block = text[start:end].strip()
            
            # If block is too large, split it
            if len(block) > self.chunk_size * 2:
                # Split by lines, keeping context
                lines = block.split('\n')
                current_lines = []
                current_length = 0
                
                for line in lines:
                    if current_length + len(line) > self.chunk_size and current_lines:
                        chunk_text = '\n'.join(current_lines)
                        chunks.append(Chunk(
                            id=f"{document_id}_chunk_{chunk_index}",
                            content=chunk_text,
                            document_id=document_id,
                            chunk_index=chunk_index,
                            start_char=start,
                            end_char=start + len(chunk_text),
                            metadata={"type": "code", "language": language},
                        ))
                        chunk_index += 1
                        current_lines = current_lines[-3:]  # Keep last 3 lines for context
                        current_length = sum(len(l) for l in current_lines)
                    
                    current_lines.append(line)
                    current_length += len(line)
                
                if current_lines:
                    chunk_text = '\n'.join(current_lines)
                    chunks.append(Chunk(
                        id=f"{document_id}_chunk_{chunk_index}",
                        content=chunk_text,
                        document_id=document_id,
                        chunk_index=chunk_index,
                        start_char=start,
                        end_char=start + len(chunk_text),
                        metadata={"type": "code", "language": language},
                    ))
                    chunk_index += 1
            else:
                chunks.append(Chunk(
                    id=f"{document_id}_chunk_{chunk_index}",
                    content=block,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    start_char=start,
                    end_char=end,
                    metadata={"type": "code", "language": language},
                ))
                chunk_index += 1
        
        return chunks
