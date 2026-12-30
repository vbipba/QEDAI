"""The reply text keeps the provider's cut-off signal (Anthropic stop_reason, OpenAI finish_reason)."""

import unittest
from types import SimpleNamespace

from backend.src.utils.model_text import ModelText, cut_off_note, is_truncated, reply_text


class TestReplyText(unittest.TestCase):
    def test_anthropic_max_tokens_is_a_cut_off(self):
        reply = reply_text(SimpleNamespace(
            content="Let me think about", response_metadata={"stop_reason": "max_tokens"},
            usage_metadata={"input_tokens": 900, "output_tokens": 32768, "total_tokens": 33668},
        ))
        self.assertTrue(reply.truncated)
        self.assertEqual((reply.output_tokens, reply.stop_reason), (32768, "max_tokens"))
        self.assertEqual(cut_off_note(reply), "cut off at the token limit after 32768 output tokens")

    def test_openai_length_is_a_cut_off_and_end_turn_is_not(self):
        self.assertTrue(reply_text(SimpleNamespace(content="x", response_metadata={"finish_reason": "length"})).truncated)
        done = reply_text(SimpleNamespace(content="x", response_metadata={"stop_reason": "end_turn"}))
        self.assertFalse(done.truncated)
        self.assertEqual(done.stop_reason, "end_turn")

    def test_plain_replies_and_content_blocks(self):
        self.assertFalse(reply_text(SimpleNamespace(content="plain")).truncated)
        self.assertEqual(reply_text("just text"), "just text")
        blocks = reply_text(SimpleNamespace(content=[{"type": "text", "text": "a"}, {"type": "thinking", "thinking": "zzz"}, {"type": "text", "text": "b"}]))
        self.assertEqual(str(blocks), "ab")

    def test_it_is_still_a_string(self):
        reply = ModelText("```lean4\nexact h\n```", truncated=True, output_tokens=5)
        self.assertIn("exact h", reply)
        self.assertEqual(reply.strip().__class__, str)  # str methods return plain str
        self.assertTrue(is_truncated(reply))
        self.assertFalse(is_truncated("plain"))
        kept = reply.with_text("exact h")
        self.assertEqual((str(kept), kept.truncated, kept.output_tokens), ("exact h", True, 5))
        self.assertIs(reply_text(kept), kept)


if __name__ == "__main__":
    unittest.main()
