"""
generator.py  —  Task 3: LLM Generator component of the RAG pipeline.

Wraps a Hugging Face text-generation pipeline so the rest of the codebase
interacts through a single generate() method.

Classes:
    Generator
"""

import logging
from typing import Optional

from src.config import LLM_MODEL, LLM_MAX_NEW_TOKENS, LLM_TEMPERATURE, PROMPT_TEMPLATE

logger = logging.getLogger(__name__)


class Generator:
    """
    LLM-based answer generator using a Hugging Face pipeline.

    The model is loaded lazily on first call to keep startup fast.

    Default model: google/flan-t5-base
    ---------------------------------------
    - Instruction-tuned seq2seq: follows "Answer:" prompts reliably.
    - Small (~250 MB) — runs on CPU without GPU requirements.
    - Easily swapped via LLM_MODEL env var for larger models
      (e.g. flan-t5-large, Mistral-7B-Instruct).
    """

    def __init__(
        self,
        model_name: str = LLM_MODEL,
        max_new_tokens: int = LLM_MAX_NEW_TOKENS,
        temperature: float = LLM_TEMPERATURE,
    ):
        self.model_name     = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature    = temperature
        self._pipeline      = None  # lazy load

    def _load(self) -> None:
        """Load the HuggingFace pipeline on first use."""
        from transformers import pipeline
        import torch

        logger.info("Loading LLM: %s …", self.model_name)
        device      = 0 if torch.cuda.is_available() else -1
        model_lower = self.model_name.lower()
        task        = "text2text-generation" if ("t5" in model_lower or "bart" in model_lower) else "text-generation"

        self._pipeline = pipeline(
            task,
            model=self.model_name,
            device=device,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
        )
        logger.info("LLM ready (task=%s, device=%s).", task, "GPU" if device == 0 else "CPU")

    def generate(
        self,
        question: str,
        context: str,
        prompt_template: Optional[str] = None,
    ) -> str:
        """
        Generate a grounded answer from question + retrieved context.

        Parameters
        ----------
        question        : user's plain-English question
        context         : formatted string of retrieved complaint chunks
        prompt_template : optional override of the default PROMPT_TEMPLATE

        Returns
        -------
        str — the generated answer text
        """
        if self._pipeline is None:
            self._load()

        template = prompt_template or PROMPT_TEMPLATE
        prompt   = template.format(context=context, question=question)

        outputs = self._pipeline(prompt)
        raw     = outputs[0] if isinstance(outputs, list) else outputs

        if isinstance(raw, dict):
            text = raw.get("generated_text", raw.get("summary_text", ""))
        else:
            text = str(raw)

        # Strip prompt prefix for decoder-only models
        if text.startswith(prompt):
            text = text[len(prompt):]

        return text.strip()
