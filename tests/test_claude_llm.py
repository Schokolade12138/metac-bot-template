import asyncio
import json
import os
import unittest
from unittest import mock

import anthropic
import httpx2

from bot import claude_llm
from bot.claude_llm import ClaudeLlm


def sse(stop_reason: str, text: str, searches: int = 0) -> str:
    usage = {"input_tokens": 1000, "output_tokens": 1}
    events = [
        {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-6", "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": 100, "server_tool_use": {"web_search_requests": searches, "web_fetch_requests": 0}}},
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


class ClaudeLlmTest(unittest.TestCase):
    def call(self, replies: list[str], llm: ClaudeLlm) -> tuple[str, list[dict]]:
        requests: list[dict] = []

        def handler(request):
            requests.append(json.loads(request.content))
            return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=replies[len(requests) - 1])

        real = anthropic.AsyncAnthropic

        def client(**kwargs):
            return real(http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)), **kwargs)

        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test"}), mock.patch.object(claude_llm.anthropic, "AsyncAnthropic", client):
            return asyncio.run(llm.invoke("question")), requests

    def test_paused_search_turn_is_continued_and_costed(self):
        claude_llm.SPENT.clear()
        llm = ClaudeLlm("claude-opus-5-6", effort="medium", max_web_searches=3)
        answer, requests = self.call([sse("pause_turn", "first ", 1), sse("end_turn", "second", 1)], llm)
        self.assertEqual(answer, "first second")
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[1]["messages"][1]["role"], "assistant")
        self.assertNotIn("temperature", requests[0])
        self.assertAlmostEqual(claude_llm.SPENT["claude-opus-5-6"], 2 * (0.004 + 0.002 + 0.01), places=6)

    def test_refusal_is_an_error(self):
        llm = ClaudeLlm("claude-opus-5-6", effort="high", allowed_tries=1)
        with self.assertRaises(RuntimeError):
            self.call([sse("refusal", "no")], llm)


if __name__ == "__main__":
    unittest.main()
