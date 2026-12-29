"""Common interface for all LLM providers, built on LangChain."""

import time
import json
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


@dataclass
class LLMResponse:
    answer: str
    latency_sec: float
    tokens_in: int
    tokens_out: int
    error: str = ""


class BaseProvider:
    """Every provider has a name, a model, prices and an ask() method."""

    name = "base"
    model = ""
    price_in = 0.0
    price_out = 0.0

    def ask(self, question):
        raise NotImplementedError


class LangChainProvider(BaseProvider):
    """Any provider with an OpenAI-style API through LangChain."""

    base_url = ""

    def __init__(self, api_key):
        if not api_key:
            raise ValueError(
                f"API key for {self.name} is missing. "
                "Add it to .env or Streamlit secrets."
            )

        self.llm = ChatOpenAI(
            model=self.model,
            api_key=api_key,
            base_url=self.base_url,
            temperature=0,
            timeout=60,
            max_retries=0,
            max_tokens=4096,
            reasoning_effort="low" if "gpt-oss" in self.model else None,
        )

    def _invoke(self, system_prompt, user_prompt):
        """Call the model. Returns (text, tokens_in, tokens_out)."""

        response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])

        if response.response_metadata.get("finish_reason") == "length":
            raise ValueError("Output token limit hit, reply was cut off")

        usage = response.usage_metadata or {}

        return (
            str(response.content).strip(),
            usage.get("input_tokens", 0),
            usage.get("output_tokens", 0),
        )

    def ask(self, question):
        return self.complete(
            "Answer in one short sentence or phrase.",
            question,
        )

    def ask_batch(self, questions):
        """Send many questions in ONE call.
        Returns (answers, latency_sec, tokens_in, tokens_out, error).
        """

        numbered = "\n".join(
            f"{i + 1}. {q}" for i, q in enumerate(questions)
        )

        answers = []
        tokens_in = 0
        tokens_out = 0
        error = ""
        start = time.time()

        try:
            text, tokens_in, tokens_out = self._invoke(
                "Answer each question in one short phrase. Reply ONLY with a JSON array "
                "of strings, one answer per question, in the same order. No extra text.",
                numbered,
            )

            first, last = text.find("["), text.rfind("]")
            if first == -1 or last == -1:
                raise ValueError(f"No JSON list in reply: {text[:100]}")

            parsed = json.loads(text[first:last + 1])

            if not isinstance(parsed, list) or len(parsed) != len(questions):
                raise ValueError(
                    f"Expected {len(questions)} answers in a JSON list"
                )

            answers = [str(a).strip() for a in parsed]

        except Exception as e:
            error = str(e)

        latency = round(time.time() - start, 2)

        return answers, latency, tokens_in, tokens_out, error

    def complete(self, system_prompt, user_prompt):
        text = ""
        tokens_in = 0
        tokens_out = 0
        error = ""
        start = time.time()

        try:
            text, tokens_in, tokens_out = self._invoke(system_prompt, user_prompt)

        except Exception as e:
            error = str(e)

        return LLMResponse(
            text,
            round(time.time() - start, 2),
            tokens_in,
            tokens_out,
            error,
        )