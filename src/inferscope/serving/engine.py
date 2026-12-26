"""The model side of the server: turn a prompt into a stream of text pieces.

One model, one request at a time. A GPU forward pass is not safe to interleave from several
threads, so a lock makes concurrent requests WAIT their turn. That is deliberate and honest:
this server does NO batching, so under load latency grows with the queue. Batching requests
together (continuous batching) is exactly what vLLM adds; see Module 5's benchmark.
"""

from __future__ import annotations

import threading
from typing import Iterator

from inferscope.generation import encode_prompt, iter_decode


class HFEngine:
    def __init__(self, model, tokenizer, device: str, model_name: str,
                 use_chat_template: bool = False):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model_name = model_name
        self.use_chat_template = use_chat_template
        self._lock = threading.Lock()

    def stream(self, prompt: str, max_new_tokens: int) -> Iterator[tuple[str, int | None]]:
        """Yield (new_text, token_id) per generated token; new_text may be '' mid-character.
        A final (text, None) carries text held back at the end; it is not a new token.

        A token can be half of a multi-byte character (emoji, accents): decoding it alone gives
        U+FFFD. We decode ALL tokens so far each step and send only the new suffix, holding
        back while the text ends in U+FFFD, so clients never see broken characters.
        """
        with self._lock:  # released when the generator finishes OR is closed (client left)
            ids = encode_prompt(self.tokenizer, prompt, self.use_chat_template, self.device)
            new_ids: list[int] = []
            sent = ""
            for token in iter_decode(
                self.model, ids, max_new_tokens, eos_id=self.tokenizer.eos_token_id
            ):
                new_ids.append(token)
                text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
                if text.endswith("\ufffd"):
                    yield "", token
                    continue
                yield text[len(sent):], token
                sent = text
            final = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            if len(final) > len(sent):  # flush anything held back at the very end
                yield final[len(sent):], None
