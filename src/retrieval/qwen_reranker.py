"""Scores passages with a Qwen3-Reranker model.

These models are language models that answer "yes" or "no" to whether a
document meets a query. The score is the probability of "yes".
"""

import torch
import transformers

_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements "
    "based on the Query and the Instruct provided. Note that the answer can "
    'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
# Says what is searched for in general terms. Nothing comes from the questions.
_INSTRUCTION = (
    "Given a question about a company's financial report, retrieve the "
    "passage whose table or text contains the figures needed to answer it"
)


class QwenReranker:
    """A Qwen3-Reranker with the `score_candidates` call of our rerankers."""

    def __init__(
        self,
        model_name: str,
        max_length: int,
        device: str,
        batch_size: int,
        fp16: bool,
    ) -> None:
        """Loads the model.

        Args:
            model_name: The Hugging Face model id.
            max_length: Longest input in tokens. The passage is cut, never the
                instructions around it.
            device: "cuda", "mps" or "cpu".
            batch_size: Passages scored at once.
            fp16: Whether to use half precision.
        """
        self.batch_size = batch_size
        self.max_length = max_length
        self._device = device
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_name, padding_side="left"
        )
        self._model = (
            transformers.AutoModelForCausalLM.from_pretrained(
                model_name, dtype=torch.float16 if fp16 else torch.float32
            )
            .to(device)
            .eval()
        )
        self._prefix = self._encode(_PREFIX)
        self._suffix = self._encode(_SUFFIX)
        self._yes_id = self._tokenizer.convert_tokens_to_ids("yes")
        self._no_id = self._tokenizer.convert_tokens_to_ids("no")

    def _encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False)

    def encode_pair(self, question: str, text: str) -> list[int]:
        """Returns the input tokens for a question and a passage."""
        body = self._encode(
            f"<Instruct>: {_INSTRUCTION}\n<Query>: {question}\n"
            f"<Document>: {text}"
        )
        room = self.max_length - len(self._prefix) - len(self._suffix)
        return self._prefix + body[:room] + self._suffix

    @torch.no_grad()
    def _score_batch(self, inputs: list[list[int]]) -> list[float]:
        batch = self._tokenizer.pad(
            {"input_ids": inputs}, padding=True, return_tensors="pt"
        ).to(self._device)
        # Only the last position is needed. All others would fill the memory.
        logits = self._model(**batch, logits_to_keep=1).logits[:, -1]
        answers = logits[:, [self._no_id, self._yes_id]].float()
        return torch.softmax(answers, dim=1)[:, 1].tolist()

    def score_candidates(self, question: str, texts: list[str]) -> list[float]:
        """Returns the probability that each passage helps with the question.

        Args:
            question: The question.
            texts: The passages.
        """
        inputs = [self.encode_pair(question, text) for text in texts]
        # Passages of similar length share a batch, which saves padding.
        order = sorted(range(len(inputs)), key=lambda i: -len(inputs[i]))
        scores = [0.0] * len(inputs)
        for start in range(0, len(order), self.batch_size):
            chosen = order[start : start + self.batch_size]
            batch_scores = self._score_batch([inputs[i] for i in chosen])
            for index, score in zip(chosen, batch_scores):
                scores[index] = score
        return scores
