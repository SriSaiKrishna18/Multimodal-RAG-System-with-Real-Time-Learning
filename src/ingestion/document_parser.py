"""
Document Parser for multiple file formats.
Supports: PDF, Markdown, Plain Text, Code files, and Images.
"""

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
import mimetypes

from PIL import Image
import pypdf
import markdown


@dataclass
class ParsedDocument:
    """Represents a parsed document with extracted content and metadata."""
    
    id: str
    content: str
    file_path: str
    file_type: str
    title: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    images: List[str] = field(default_factory=list)  # Paths to extracted images
    created_at: datetime = field(default_factory=datetime.utcnow)
    
    def __post_init__(self):
        if not self.id:
            # Generate ID from content hash
            self.id = hashlib.sha256(
                f"{self.file_path}:{self.content[:1000]}".encode()
            ).hexdigest()[:16]


class DocumentParser:
    """Multi-format document parser with extensible architecture."""
    
    SUPPORTED_EXTENSIONS = {
        ".pdf": "pdf",
        ".md": "markdown", 
        ".markdown": "markdown",
        ".txt": "text",
        ".py": "code",
        ".js": "code",
        ".ts": "code",
        ".java": "code",
        ".cpp": "code",
        ".c": "code",
        ".go": "code",
        ".rs": "code",
        ".rb": "code",
        ".html": "code",
        ".css": "code",
        ".json": "text",
        ".yaml": "text",
        ".yml": "text",
        ".png": "image",
        ".jpg": "image",
        ".jpeg": "image",
        ".gif": "image",
        ".webp": "image",
    }
    
    def __init__(self):
        self._parsers = {
            "pdf": self._parse_pdf,
            "markdown": self._parse_markdown,
            "text": self._parse_text,
            "code": self._parse_code,
            "image": self._parse_image,
        }
    
    def parse(self, file_path: str) -> ParsedDocument:
        """Parse a document from the given file path."""
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = path.suffix.lower()
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {extension}")
        
        file_type = self.SUPPORTED_EXTENSIONS[extension]
        parser = self._parsers[file_type]
        
        content, metadata, images = parser(path)
        
        return ParsedDocument(
            id="",  # Will be auto-generated
            content=content,
            file_path=str(path.absolute()),
            file_type=file_type,
            title=metadata.get("title", path.stem),
            metadata=metadata,
            images=images,
        )
    
    def parse_bytes(
        self, 
        content: bytes, 
        filename: str, 
        mime_type: Optional[str] = None
    ) -> ParsedDocument:
        """Parse a document from bytes content."""
        # Determine file type from filename or mime type
        extension = Path(filename).suffix.lower()
        
        if extension not in self.SUPPORTED_EXTENSIONS:
            if mime_type:
                extension = mimetypes.guess_extension(mime_type) or ""
        
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Cannot determine file type for: {filename}")
        
        file_type = self.SUPPORTED_EXTENSIONS[extension]
        
        # For now, write to temp and parse (can be optimized later)
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as f:
            f.write(content)
            temp_path = f.name
        
        try:
            doc = self.parse(temp_path)
            doc.file_path = filename  # Use original filename
            return doc
        finally:
            Path(temp_path).unlink(missing_ok=True)
    
    def _parse_pdf(self, path: Path) -> tuple[str, Dict[str, Any], List[str]]:
        """Parse PDF documents."""
        content_parts = []
        metadata = {}
        images = []
        
        with open(path, "rb") as f:
            reader = pypdf.PdfReader(f)
            
            # Extract metadata
            if reader.metadata:
                metadata = {
                    "title": reader.metadata.get("/Title", path.stem),
                    "author": reader.metadata.get("/Author", ""),
                    "subject": reader.metadata.get("/Subject", ""),
                    "creator": reader.metadata.get("/Creator", ""),
                    "pages": len(reader.pages),
                }
            
            # Extract text from each page
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    content_parts.append(f"[Page {i + 1}]\n{text}")
        
        return "\n\n".join(content_parts), metadata, images
    
    def _parse_markdown(self, path: Path) -> tuple[str, Dict[str, Any], List[str]]:
        """Parse Markdown documents."""
        content = path.read_text(encoding="utf-8")
        
        # Extract title from first heading
        title = path.stem
        lines = content.split("\n")
        for line in lines:
            if line.startswith("# "):
                title = line[2:].strip()
                break
        
        metadata = {
            "title": title,
            "format": "markdown",
            "size_bytes": path.stat().st_size,
        }
        
        # Convert to plain text for indexing (remove markdown syntax)
        # Keep the raw markdown as the content for now
        return content, metadata, []
    
    def _parse_text(self, path: Path) -> tuple[str, Dict[str, Any], List[str]]:
        """Parse plain text documents."""
        content = path.read_text(encoding="utf-8")
        
        metadata = {
            "title": path.stem,
            "format": "text",
            "size_bytes": path.stat().st_size,
        }
        
        return content, metadata, []
    
    def _parse_code(self, path: Path) -> tuple[str, Dict[str, Any], List[str]]:
        """Parse source code files."""
        content = path.read_text(encoding="utf-8")
        
        # Detect language from extension
        lang_map = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".java": "java",
            ".cpp": "cpp",
            ".c": "c",
            ".go": "go",
            ".rs": "rust",
            ".rb": "ruby",
            ".html": "html",
            ".css": "css",
        }
        
        language = lang_map.get(path.suffix.lower(), "unknown")
        
        metadata = {
            "title": path.name,
            "format": "code",
            "language": language,
            "size_bytes": path.stat().st_size,
            "lines": content.count("\n") + 1,
        }
        
        return content, metadata, []
    
    def _parse_image(self, path: Path) -> tuple[str, Dict[str, Any], List[str]]:
        """Parse image files - extract metadata for multimodal search."""
        with Image.open(path) as img:
            metadata = {
                "title": path.stem,
                "format": "image",
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
                "image_format": img.format,
            }
        
        # For images, return path for later CLIP embedding
        content = f"[Image: {path.name}] Size: {metadata['width']}x{metadata['height']}"
        
        return content, metadata, [str(path.absolute())]
    
    @classmethod
    def get_supported_extensions(cls) -> List[str]:
        """Get list of supported file extensions."""
        return list(cls.SUPPORTED_EXTENSIONS.keys())
