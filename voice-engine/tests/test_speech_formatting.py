import asyncio
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")

from speech_formatting import markdown_to_speech  # noqa: E402
import server  # noqa: E402


class MarkdownSpeechFormattingTests(unittest.TestCase):
    def test_requested_langchain_example(self):
        source = (
            "The LangChain Flask Chatbot: **Text Splitting & Embedding.** "
            "The scraped content is broken down using..."
        )
        self.assertEqual(
            markdown_to_speech(source),
            "The LangChain Flask Chatbot. Text Splitting and Embedding. "
            "The scraped content is broken down using...",
        )

    def test_headings_lists_and_ordinary_paragraphs(self):
        source = (
            "## Overview\n\nA **bold** and *italic* sentence with C#, TCP/IP, and 3.14.\n\n"
            "- First point\n- Second point\n\n1. First step\n2. Second step"
        )
        self.assertEqual(
            markdown_to_speech(source),
            "Overview.\n\nA bold and italic sentence with C#, TCP/IP, and 3.14.\n\n"
            "First point.\nSecond point.\n\nFirst step.\nSecond step.",
        )

    def test_inline_code_and_links_keep_readable_labels(self):
        source = "Call `embed_content()` and see [Google AI](https://ai.google.dev/docs)."
        self.assertEqual(markdown_to_speech(source), "Call embed_content() and see Google AI.")

    def test_code_blocks_are_not_spoken_as_source(self):
        source = "```python\nprint('hello')\n```\nThe result is ready."
        self.assertEqual(
            markdown_to_speech(source),
            "I've included a code example on screen.\nThe result is ready.",
        )

    def test_non_markdown_sentence_punctuation_is_preserved(self):
        source = "ARIN.AI uses version 1.2. Keep C#, TCP/IP, and normal punctuation."
        self.assertEqual(markdown_to_speech(source), source)

    def test_speak_route_sends_clean_text_to_piper(self):
        source = (
            "The LangChain Flask Chatbot: **Text Splitting & Embedding.** "
            "The scraped content is broken down using..."
        )
        expected = markdown_to_speech(source)

        class FakeVoice:
            received_text = ""

            def synthesize_wav(self, text, wav_file, syn_config):
                self.received_text = text
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(22050)
                wav_file.writeframes(b"\x00\x00")

        visitor = server.sessions.create()
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/speak",
            "headers": [
                (b"x-arin-session", visitor.session_id.encode()),
                (b"x-arin-token", visitor.token.encode()),
            ],
        }
        fake_voice = FakeVoice()
        old_voice = server.voice
        server.voice = fake_voice
        try:
            response = asyncio.run(
                server.speak(server.SpeechRequest(text=source), server.Request(scope))
            )
        finally:
            server.sessions.remove(visitor.session_id)
            server.voice = old_voice

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake_voice.received_text, expected)
        self.assertIn(b"RIFF", response.body[:12])


if __name__ == "__main__":
    unittest.main()
