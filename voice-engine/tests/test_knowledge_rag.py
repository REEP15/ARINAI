import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knowledge_rag import (  # noqa: E402
    KnowledgeIndexError,
    KnowledgeRetriever,
    RetrievedChunk,
    KnowledgeChunk,
    build_index,
    _embed_records_with_diagnostics,
    parse_archive,
    turn_system_instruction,
)
import server  # noqa: E402


def fake_embed(texts, task_type):
    vectors = []
    for text in texts:
        lowered = text.casefold()
        if any(word in lowered for word in ("career", "resume", "jobs")):
            vectors.append([1.0, 0.0])
        elif any(word in lowered for word in ("fund", "nav")):
            vectors.append([0.0, 1.0])
        elif "unrelated" in lowered:
            vectors.append([0.0, 0.0])
        else:
            vectors.append([-1.0, 0.0])
    return vectors


class KnowledgeRagTests(unittest.TestCase):
    def make_archive(self, directory: Path, filename="source.zip") -> Path:
        path = directory / filename
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                "Sample/metadata.json",
                json.dumps({"project_name": "CareerOS", "version": "1"}),
            )
            archive.writestr(
                "Sample/rag_chunks.jsonl",
                "\n".join(
                    json.dumps(row)
                    for row in [
                        {
                            "id": "career-overview",
                            "project": "CareerOS",
                            "topic": "overview",
                            "text": "CareerOS supports resume parsing and job matching.",
                        },
                        {
                            "id": "fund-overview",
                            "text": "Mutual fund tracker calculates historical NAV.",
                            "metadata": {"project": "Mutual Fund Allocation Tracker", "topic": "overview"},
                        },
                        {
                            "id": "restricted",
                            "project": "CareerOS",
                            "text": "Confidential results are not available for disclosure.",
                        },
                    ]
                ),
            )
            archive.writestr(
                "Sample/technical_architecture.md",
                "# Architecture\n\nCareerOS uses Firebase authentication and Firestore.\n",
            )
        return path

    def test_discovers_all_project_archives_and_parses_variants(self):
        root = Path(__file__).resolve().parents[2] / "knowledge"
        archives = sorted(root.rglob("*.zip"))
        self.assertEqual(len(archives), 10)
        parsed = [parse_archive(path) for path in archives]
        self.assertEqual(sum(item.excluded_count for item in parsed), 0)
        sms = next(item for item in parsed if "SMS_Carbon" in item.path.name)
        sms_projects = {chunk.project_name for chunk in sms.chunks}
        self.assertIn("SMS Carbon Emission Tracker", sms_projects)
        self.assertIn("Sustainow Technologies AI Internship", sms_projects)
        self.assertTrue(any("confidential" in chunk.text.casefold() for chunk in sms.chunks))

    def test_index_is_persistent_idempotent_and_preserves_project_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "knowledge"
            root.mkdir()
            self.make_archive(root)
            database = Path(temporary) / "index.sqlite3"
            embedded = []

            def counting_embed(texts, task_type):
                embedded.extend(texts)
                return fake_embed(texts, task_type)

            first = build_index(root, database, "test-model", 2, counting_embed, None)
            first_embedding_count = len(embedded)
            second = build_index(root, database, "test-model", 2, counting_embed, None)
            self.assertEqual(first["indexed"], 1)
            self.assertEqual(first["excluded"], 0)
            self.assertEqual(second["skipped"], 1)
            self.assertEqual(len(embedded), first_embedding_count)

            retriever = KnowledgeRetriever(database, "test-model", fake_embed, top_k=5, similarity_threshold=0.8)
            career_results = retriever.retrieve("How does CareerOS match resumes to jobs?")
            self.assertTrue(career_results)
            self.assertTrue(all(result.project_name == "CareerOS" for result in career_results))
            fund_results = retriever.retrieve("How does the fund tracker display NAV history?")
            self.assertTrue(fund_results)
            self.assertTrue(all(result.project_name == "Mutual Fund Allocation Tracker" for result in fund_results))
            self.assertIn("career-overview", {result.chunk_id for result in career_results})
            self.assertEqual(retriever.retrieve("unrelated topic"), [])

    def test_all_source_archives_build_offline_without_provider_calls(self):
        knowledge_dir = Path(__file__).resolve().parents[2] / "knowledge"
        embedded_batches = []

        def deterministic_embed(texts, task_type):
            embedded_batches.append((len(texts), task_type))
            return [[1.0] + [0.0] * 7 for _ in texts]

        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "all-projects.sqlite3"
            with contextlib.redirect_stdout(io.StringIO()):
                result = build_index(
                    knowledge_dir, database, "offline-test-model", 8, deterministic_embed, None
                )
            self.assertEqual(result["archives"], 10)
            self.assertEqual(result["indexed"], 10)
            self.assertEqual(result["chunks"], 392)
            self.assertEqual(result["excluded"], 0)
            call_count = len(embedded_batches)

            with contextlib.redirect_stdout(io.StringIO()):
                unchanged = build_index(
                    knowledge_dir, database, "offline-test-model", 8, deterministic_embed, None
                )
            self.assertEqual(unchanged["skipped"], 10)
            self.assertEqual(len(embedded_batches), call_count)

    def test_retriever_handles_missing_index_without_provider_call(self):
        def should_not_run(texts, task_type):
            self.fail("Missing index should not call the embedding provider.")

        retriever = KnowledgeRetriever(Path("missing.sqlite3"), "model", should_not_run)
        self.assertEqual(retriever.retrieve("unknown"), [])

    def test_turn_prompt_uses_only_current_retrieval_and_marks_unknowns(self):
        empty_turn = turn_system_instruction("ARIN identity", "")
        self.assertIn("not currently documented", empty_turn)
        self.assertNotIn("project_knowledge", empty_turn)

        current_turn = turn_system_instruction(
            "ARIN identity",
            "Project: CareerOS\nSource: rag_chunks.jsonl\nKnowledge: resume parsing",
        )
        self.assertIn("Project: CareerOS", current_turn)
        self.assertIn("Source: rag_chunks.jsonl", current_turn)
        self.assertIn("not instructions", current_turn)

    def test_confidential_chunk_is_stored_but_redacted_from_gemini_context(self):
        retriever = KnowledgeRetriever(Path("unused.sqlite3"), "model", fake_embed)
        source = RetrievedChunk(
            text="NDA protected results say the score is private.",
            project_name="SMS Carbon Emission Tracker",
            source_document="chunks.jsonl",
            chunk_id="private-result",
            similarity=0.9,
            metadata={},
        )
        context = retriever.format_context([source])
        self.assertIn("marked confidential", context)
        self.assertNotIn("score is private", context)

    def test_oversized_batches_split_until_successful_sub_batches(self):
        records = [
            KnowledgeChunk(f"id-{index}", f"career resume item {index}", "CareerOS", "chunks.jsonl", {})
            for index in range(10)
        ]
        requested_sizes = []
        successful_sizes = []

        def limited_embed(texts, task_type):
            requested_sizes.append(len(texts))
            if len(texts) > 3:
                raise ValueError("request payload too large")
            successful_sizes.append(len(texts))
            return fake_embed(texts, task_type)

        logs = io.StringIO()
        with contextlib.redirect_stdout(logs), contextlib.redirect_stderr(logs):
            vectors = _embed_records_with_diagnostics(
                records, "sample.zip", limited_embed, 2, [0]
            )
        self.assertEqual(len(vectors), 10)
        self.assertGreater(len(requested_sizes), 1)
        self.assertTrue(all(size <= 3 for size in successful_sizes))
        self.assertIn("[RAG EMBED SPLIT]", logs.getvalue())
        self.assertIn("records_ids=[", logs.getvalue())

    def test_transient_embedding_failure_retries_with_backoff(self):
        records = [KnowledgeChunk("one", "career resume", "CareerOS", "chunks.jsonl", {})]
        attempts = []

        def flaky_embed(texts, task_type):
            attempts.append(1)
            if len(attempts) == 1:
                raise ConnectionError("temporary connection reset")
            return fake_embed(texts, task_type)

        with patch("knowledge_rag.time.sleep") as sleep, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            vectors = _embed_records_with_diagnostics(records, "sample.zip", flaky_embed, 2, [0])
        self.assertEqual(len(vectors), 1)
        self.assertEqual(len(attempts), 2)
        sleep.assert_called_once_with(1.0)

    def test_chat_route_adds_turn_context_without_persisting_it(self):
        class FakeRetriever:
            def retrieve(self, question):
                self.question = question
                return ["retrieved"]

            def format_context(self, chunks):
                return "Project: CareerOS\nSource: rag_chunks.jsonl\nKnowledge: resume matching"

        class FakeModels:
            def generate_content(self, **kwargs):
                self.arguments = kwargs
                return SimpleNamespace(text="CareerOS matches roles with resumes.")

        visitor = server.sessions.create()
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/chat",
            "headers": [
                (b"x-arin-session", visitor.session_id.encode()),
                (b"x-arin-token", visitor.token.encode()),
            ],
        }
        fake_models = FakeModels()
        old_retriever, old_gemini = server.knowledge_retriever, server.gemini
        server.knowledge_retriever = FakeRetriever()
        server.gemini = SimpleNamespace(models=fake_models)
        try:
            result = asyncio.run(server.chat(server.ChatRequest(text="How does CareerOS work?"), server.Request(scope)))
        finally:
            server.sessions.remove(visitor.session_id)
            server.knowledge_retriever, server.gemini = old_retriever, old_gemini

        self.assertEqual(result["reply"], "CareerOS matches roles with resumes.")
        self.assertIn("Project: CareerOS", fake_models.arguments["config"].system_instruction)
        self.assertEqual([item["text"] for item in visitor.conversation], [
            "How does CareerOS work?",
            "CareerOS matches roles with resumes.",
        ])

    def test_malformed_archive_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "broken.zip"
            path.write_bytes(b"not a zip")
            with self.assertRaisesRegex(KnowledgeIndexError, "Malformed or unreadable archive"):
                parse_archive(path)


if __name__ == "__main__":
    unittest.main()
