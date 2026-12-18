"""
Local LLM handler: runs a small instruction-tuned model inside the app
with transformers. No API, token or account needed.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_INPUT_TOKENS = 1500
MAX_NEW_TOKENS = 256

SYSTEM_INSTRUCTIONS = (
    "You are an enterprise document assistant. Answer the user's question "
    "using only the provided context. If the context does not contain "
    "sufficient information to answer the question, state that clearly "
    "instead of guessing. Respond in a professional, concise, and factual "
    "tone. Do not use emojis or informal language."
)

NO_CONTEXT_MESSAGE = (
    "I could not find sufficient information in the uploaded documents "
    "to answer this question."
)


@dataclass
class ContextChunk:
    text: str
    source: str


class LLMGenerationError(Exception):
    """Raised when the language model fails to load or generate a response."""


class LLMHandler:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            self.model.eval()
        except Exception as exc:
            traceback.print_exc()
            raise LLMGenerationError(f"Unable to load model: {exc!r}") from exc

    def generate_answer(self, question: str, context_chunks: List[ContextChunk]) -> str:
        if not context_chunks:
            return NO_CONTEXT_MESSAGE

        context_text = "\n\n".join(
            f"[Source: {c.source}]\n{c.text}" for c in context_chunks
        )
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {
                "role": "user",
                "content": (
                    f"Context:\n{context_text}\n\n"
                    f"Question: {question}\n\n"
                    "Provide a clear and professional answer based solely on the context above."
                ),
            },
        ]

        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS
            )
            with torch.inference_mode():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
            answer = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            return answer or NO_CONTEXT_MESSAGE
        except Exception as exc:
            traceback.print_exc()
            raise LLMGenerationError(f"Could not generate a response: {exc!r}") from exc
