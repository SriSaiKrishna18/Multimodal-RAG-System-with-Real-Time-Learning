"""
LLM Client supporting multiple providers (Ollama, OpenAI).
Implements streaming, error handling, and retry logic.
"""

from abc import ABC, abstractmethod
from typing import Optional, AsyncIterator, Dict, Any, List
import asyncio

from tenacity import retry, stop_after_attempt, wait_exponential, wait_fixed

from ..config import settings


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """Generate a response."""
        pass
    
    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """Generate a streaming response."""
        pass


class OllamaProvider(BaseLLMProvider):
    """Ollama LLM provider for local models."""
    
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2:latest",
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = None
    
    async def _get_client(self):
        """Get or create HTTP client with extended timeout for CPU-based generation."""
        if self._client is None:
            import httpx
            # 5 minute timeout for CPU-based LLM generation
            self._client = httpx.AsyncClient(timeout=300.0)
        return self._client
    
    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,  # Increased for comprehensive answers
    ) -> str:
        """Generate using Ollama API."""
        client = await self._get_client()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = await client.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            },
        )
        response.raise_for_status()
        
        data = response.json()
        return data.get("message", {}).get("content", "")
    
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """Generate streaming response using Ollama API."""
        client = await self._get_client()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        async with client.stream(
            "POST",
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": True,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            },
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line:
                    import json
                    try:
                        data = json.loads(line)
                        content = data.get("message", {}).get("content", "")
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        continue
    
    async def list_models(self) -> List[str]:
        """List available models."""
        client = await self._get_client()
        response = await client.get(f"{self.base_url}/api/tags")
        response.raise_for_status()
        data = response.json()
        return [m["name"] for m in data.get("models", [])]


class OpenAIProvider(BaseLLMProvider):
    """OpenAI LLM provider."""
    
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4-turbo-preview",
    ):
        self.api_key = api_key
        self.model = model
        self._client = None
    
    def _get_client(self):
        """Get or create OpenAI client."""
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self.api_key)
        return self._client
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """Generate using OpenAI API."""
        client = self._get_client()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        return response.choices[0].message.content or ""
    
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """Generate streaming response using OpenAI API."""
        client = self._get_client()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        stream = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class LLMClient:
    """
    High-level LLM client with provider abstraction.
    Handles provider selection, error recovery, and conversation management.
    """
    
    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ):
        provider = provider or settings.llm_provider
        
        if provider == "openai":
            model = model or settings.openai_model
            self._provider = OpenAIProvider(
                api_key=settings.openai_api_key,
                model=model,
            )
        else:  # Default to Ollama
            model = model or settings.ollama_model
            self._provider = OllamaProvider(
                base_url=settings.ollama_base_url,
                model=model,
            )
        
        self._conversation_history: List[Dict[str, str]] = []
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        use_conversation: bool = False,
    ) -> str:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            use_conversation: Whether to include conversation history
            
        Returns:
            Generated text response
        """
        if use_conversation and self._conversation_history:
            # Include previous messages in prompt
            history = "\n".join([
                f"{msg['role']}: {msg['content']}"
                for msg in self._conversation_history[-6:]  # Last 3 exchanges
            ])
            full_prompt = f"{history}\nuser: {prompt}"
        else:
            full_prompt = prompt
        
        response = await self._provider.generate(
            prompt=full_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        if use_conversation:
            self._conversation_history.append({"role": "user", "content": prompt})
            self._conversation_history.append({"role": "assistant", "content": response})
        
        return response
    
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """
        Generate a streaming response.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Yields:
            Response chunks as they are generated
        """
        async for chunk in self._provider.generate_stream(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            yield chunk
    
    def clear_conversation(self):
        """Clear conversation history."""
        self._conversation_history.clear()
    
    async def check_health(self) -> bool:
        """Check if the LLM provider is available using fast API ping."""
        try:
            if isinstance(self._provider, OllamaProvider):
                # Fast ping to Ollama API
                import httpx
                async with httpx.AsyncClient(timeout=5.0) as client:
                    response = await client.get(f"{self._provider.base_url}/api/version")
                    return response.status_code == 200
            else:
                # For OpenAI, just verify client exists
                return self._provider._client is not None or self._provider.api_key
        except Exception:
            return False
