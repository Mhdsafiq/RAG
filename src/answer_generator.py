"""Answer generation using local ChatOllama and strict grounding prompts."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_TEMPERATURE,
    OLLAMA_BASE_URL,
    REFUSAL_MESSAGE,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
)
from src.retriever import DocumentRetriever, RetrievedChunk


class AnswerGenerationError(RuntimeError):
    """Raised when the local LLM fails to generate an answer."""


def is_refusal_response(answer: str) -> bool:
    """Detect whether an answer is a refusal due to insufficient context."""
    normalized = (answer or "").strip().lower()
    if not normalized:
        return True
    refusal_markers = (
        REFUSAL_MESSAGE.lower().rstrip("."),
        "i don't know based on the provided documents",
        "i do not know based on the provided documents",
        "not mentioned in the provided documents",
        "cannot answer based on the provided documents",
    )
    return any(marker in normalized for marker in refusal_markers)


class AnswerGenerator:
    """Generates strictly grounded answers from retrieved document excerpts."""

    def __init__(
        self,
        model_name: str = DEFAULT_CHAT_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        temperature: float = DEFAULT_TEMPERATURE,
        llm: BaseChatModel | None = None,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url
        self.temperature = temperature
        self._custom_llm = llm

        self._prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", USER_PROMPT_TEMPLATE),
            ]
        )
        self._parser = StrOutputParser()

    def _get_llm(self, model_name: str | None = None) -> BaseChatModel:
        """Return the configured LLM client (or injected test LLM)."""
        if self._custom_llm is not None:
            return self._custom_llm

        selected_model = model_name or self.model_name
        return ChatOllama(
            model=selected_model,
            base_url=self.base_url,
            temperature=self.temperature,
        )

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        model_name: str | None = None,
    ) -> str:
        """Generate an answer grounded strictly in the provided retrieved chunks."""
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not chunks:
            return REFUSAL_MESSAGE

        context = DocumentRetriever.build_context(chunks)
        llm = self._get_llm(model_name=model_name)
        chain = self._prompt | llm | self._parser

        try:
            response = chain.invoke(
                {
                    "context": context,
                    "question": question.strip(),
                }
            )
        except Exception as exc:
            raise AnswerGenerationError(
                f"Failed to generate answer with model '{model_name or self.model_name}': {exc}"
            ) from exc

        cleaned = (response or "").strip()
        return cleaned if cleaned else REFUSAL_MESSAGE

