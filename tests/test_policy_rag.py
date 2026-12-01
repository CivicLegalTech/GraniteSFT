import tempfile
import unittest
from pathlib import Path
import json

from granitesft.policy_rag import (
    PolicyChunk,
    chunk_text,
    format_evidence_answer,
    load_index,
    save_index,
    search_policy_chunks,
)
from granitesft.training.data import prepare_chat_examples, prepare_grounded_corpus
from granitesft.training.train import (
    add_assistant_generation_markers,
    validate_assistant_supervision,
    validate_chat_jsonl,
    validate_output_directory,
    validate_training_approval,
)
from granitesft.case_rag import (
    CaseChunk,
    format_case_analysis,
    search_cases,
)
from granitesft.authority_analyzer import (
    collect_evidence,
    format_authority_report,
    route_authorities,
)
from granitesft.statute_rag import StatuteChunk, search_statutes


class PolicyRagTests(unittest.TestCase):
    def test_assistant_generation_markers_are_added_once(self) -> None:
        template = (
            "    {%- elif message.role == 'assistant' %}\n"
            "        {{- '<|start_of_role|>' + message.role + "
            "'<|end_of_role|>' + content.val }}\n"
            r"        {{- '<|end_of_text|>\n' }}" "\n"
            "    {%- elif message.role == 'tool' %}"
        )

        marked = add_assistant_generation_markers(template)

        self.assertIn("{% generation %}{{- content.val }}", marked)
        self.assertIn("{% endgeneration %}", marked)
        self.assertEqual(add_assistant_generation_markers(marked), marked)
        with self.assertRaises(ValueError):
            add_assistant_generation_markers("unsupported template")

    def test_assistant_supervision_rejects_empty_targets(self) -> None:
        with self.assertRaisesRegex(ValueError, "no assistant tokens"):
            validate_assistant_supervision(
                [{"labels": [-100, -100]}],
                "Validation",
            )
        self.assertEqual(
            validate_assistant_supervision(
                [{"labels": [-100, 5, 6]}],
                "Validation",
            ),
            2,
        )

    def test_training_requires_rights_and_quality_approval(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train_file = root / "train.jsonl"
            train_file.write_text("{}\n", encoding="utf-8")
            manifest_path = root / "training_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "rights_status": "rights_cleared",
                        "expert_review_status": "not_reviewed",
                        "policy_accuracy_status": "verified",
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "expert_review_status=reviewed"):
                validate_training_approval({"training": {}}, train_file)

            manifest_path.write_text(
                json.dumps(
                    {
                        "rights_status": "rights_cleared",
                        "expert_review_status": "reviewed",
                        "policy_accuracy_status": "verified",
                    }
                ),
                encoding="utf-8",
            )
            validate_training_approval({"training": {}}, train_file)

    def test_training_refuses_to_overwrite_nonempty_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "adapter"
            output_dir.mkdir()
            (output_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "preserve existing artifacts"):
                validate_output_directory(output_dir, dry_run=False)
            validate_output_directory(output_dir, dry_run=True)

    def test_explicit_statute_citation_is_ranked_first(self) -> None:
        statute = StatuteChunk(
            year=2026,
            chapter="901",
            section="901.15",
            title="901.15 Arrest",
            file_name="901.15.md",
            chunk_index=0,
            text="An officer may arrest when probable cause exists.",
        )
        evidence = collect_evidence(
            "What does Florida Statutes section 901.15 say?",
            statute_results=[(statute, 1.0)],
        )
        self.assertEqual(evidence[0].citation, "Florida Statutes § 901.15 (2026)")

    def test_statute_search_prefers_explicit_section_number(self) -> None:
        chunks = [
            StatuteChunk(
                year=2026,
                chapter="790",
                section="790.02",
                title="790.02 Officer arrest",
                file_name="790.02.md",
                chunk_index=0,
                text="An officer may arrest with probable cause.",
            ),
            StatuteChunk(
                year=2026,
                chapter="901",
                section="901.15",
                title="901.15 Arrest by officer",
                file_name="901.15.md",
                chunk_index=0,
                text="Probable cause arrests are described here.",
            ),
        ]
        results = search_statutes("What does section 901.15 say?", chunks, top_k=2)
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0][0].section, "901.15")

    def test_authority_router_distinguishes_legal_sources(self) -> None:
        self.assertEqual(route_authorities("What does Florida Statute 790.02 say?"), ["statutes"])
        self.assertIn("cases", route_authorities("Did the court find qualified immunity?"))
        self.assertIn("policies", route_authorities("What does OPD policy require for AEDs?"))

    def test_authority_report_handles_no_evidence(self) -> None:
        report = format_authority_report(
            "Unknown question",
            ["statutes", "cases"],
            [],
        )
        self.assertIn("No directly matching evidence", report)
        self.assertIn("Do not infer an answer", report)

    def test_chunk_text_overlaps_and_preserves_content(self) -> None:
        text = "alpha beta gamma delta epsilon zeta eta theta"
        chunks = chunk_text(text, max_chars=20, overlap_chars=5)

        self.assertGreater(len(chunks), 1)
        self.assertEqual(" ".join(chunks).replace("  ", " ").split()[0], "alpha")
        self.assertTrue(all(len(chunk) <= 20 for chunk in chunks))

    def test_index_round_trip_and_exact_policy_search(self) -> None:
        expected = [
            PolicyChunk(
                source_file="1101.7-life-saving-devices.pdf",
                policy_number="1101.7",
                title="Life Saving Devices",
                page=2,
                chunk_index=0,
                text="Automated external defibrillator training and AED procedures.",
            ),
            PolicyChunk(
                source_file="1128.27-use-of-force.pdf",
                policy_number="1128.27",
                title="Use of Force",
                page=4,
                chunk_index=0,
                text="Use of force reporting and review procedures.",
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "policy-index.jsonl"
            save_index(expected, index_path)
            loaded = load_index(index_path)

        results = search_policy_chunks("1101.7 AED defibrillator", loaded, top_k=2)
        self.assertEqual(results[0][0].policy_number, "1101.7")
        self.assertTrue(all(result[0].policy_number == "1101.7" for result in results))
        self.assertEqual(results[0][0].citation, 'Policy 1101.7, "Life Saving Devices", p. 2')

    def test_search_returns_no_results_for_unmatched_terms(self) -> None:
        chunks = [
            PolicyChunk("a.pdf", "1101.7", "Life Saving Devices", 1, 0, "AED emergency equipment.")
        ]
        self.assertEqual(search_policy_chunks("quantum astrophysics", chunks), [])

    def test_ask_returns_verbatim_sentences_with_page_citations(self) -> None:
        chunk = PolicyChunk(
            "1101.7-life-saving-devices.pdf",
            "1101.7",
            "Life Saving Devices",
            2,
            0,
            "Preventative maintenance checks will be conducted at the beginning of each shift. "
            "Each operator assigned an AED shall verify that the equipment is operational by "
            "conducting a battery check. The officer shall inspect the AED to ensure the pads "
            "are securely wrapped in plastic.",
        )
        answer = format_evidence_answer(
            "What does policy 1101.7 require for AED inspections at the start of a shift?",
            [(chunk, 1.0)],
        )

        self.assertIn(
            '"Preventative maintenance checks will be conducted at the beginning of each shift."',
            answer,
        )
        self.assertIn(
            '"Each operator assigned an AED shall verify that the equipment is operational by conducting a battery check."',
            answer,
        )
        self.assertIn("Policy 1101.7, \"Life Saving Devices\", p. 2", answer)
        self.assertNotIn("annual", answer.lower())
        self.assertNotIn("trauma victim", answer)
        self.assertNotIn("Replacement pads", answer)

    def test_chunking_rejects_invalid_overlap(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("some text", max_chars=20, overlap_chars=20)

    def test_prepare_chat_examples_creates_train_and_validation_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            chunks_file = root / "chunks.jsonl"
            train_file = root / "train.jsonl"
            validation_file = root / "validation.jsonl"
            chunks = [
                {
                    "policy_number": "1101.7",
                    "title": "Life Saving Devices",
                    "page": 1,
                    "text": "AED training is required.",
                },
                {
                    "policy_number": "1101.7",
                    "title": "Life Saving Devices",
                    "page": 2,
                    "text": "AED inspections occur at the start of each shift.",
                },
                {
                    "policy_number": "1128.27",
                    "title": "Use of Force",
                    "page": 4,
                    "text": "Use of force reports must be documented.",
                },
            ]
            chunks_file.write_text(
                "".join(json.dumps(chunk) + "\n" for chunk in chunks),
                encoding="utf-8",
            )

            train_count, validation_count = prepare_chat_examples(
                chunks_file,
                train_file,
                validation_file,
                validation_fraction=0.34,
                seed=7,
            )

            self.assertGreater(train_count, 0)
            self.assertGreater(validation_count, 0)
            self.assertEqual(train_count + validation_count, 6)
            train_rows = [
                json.loads(line)
                for line in train_file.read_text(encoding="utf-8").splitlines()
            ]
            validation_rows = [
                json.loads(line)
                for line in validation_file.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(train_rows), train_count)
            self.assertEqual(len(validation_rows), validation_count)
            self.assertEqual(train_rows[0]["messages"][0]["role"], "system")
            self.assertIn("Retrieved context:", train_rows[0]["messages"][1]["content"])
            self.assertIn("Source: Policy", train_rows[0]["messages"][2]["content"])

    def test_prepare_grounded_corpus_includes_sources_and_excludes_cases(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            statute_index = root / "statutes.jsonl"
            policy_index = root / "policies.jsonl"
            train_file = root / "train.jsonl"
            validation_file = root / "validation.jsonl"
            statute_index.write_text(
                json.dumps({
                    "year": 2026,
                    "chapter": "1",
                    "section": "1.01",
                    "title": "1.01 Definitions",
                    "file_name": "Chapter_1/0001.01.md",
                    "chunk_index": 0,
                    "text": "The singular includes the plural.",
                }) + "\n",
                encoding="utf-8",
            )
            policy_index.write_text(
                json.dumps({
                    "source_file": "policy.pdf",
                    "policy_number": "1101.7",
                    "title": "Life Saving Devices",
                    "page": 1,
                    "chunk_index": 0,
                    "text": "AED training is required.",
                }) + "\n",
                encoding="utf-8",
            )

            train_count, validation_count = prepare_grounded_corpus(
                statute_index,
                policy_index,
                train_file,
                validation_file,
                validation_fraction=0.5,
                seed=7,
            )
            rows = []
            for path in (train_file, validation_file):
                rows.extend(
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                )

            self.assertGreater(train_count + validation_count, 0)
            self.assertTrue(all("_source" not in row for row in rows))
            self.assertTrue(
                any("Florida Statutes §" in row["messages"][1]["content"] for row in rows)
            )
            self.assertTrue(
                any("Policy 1101.7" in row["messages"][1]["content"] for row in rows)
            )
            statute_row = next(
                row
                for row in rows
                if "Florida Statutes §" in row["messages"][1]["content"]
            )
            self.assertLess(
                len(statute_row["messages"][1]["content"]),
                1800,
            )
            manifest = json.loads(
                (root / "training_manifest.json").read_text(encoding="utf-8")
            )
            self.assertFalse(manifest["civil_cases_included"])

    def test_prepare_grounded_corpus_splits_policy_documents_as_groups(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            statute_index = root / "statutes.jsonl"
            policy_index = root / "policies.jsonl"
            train_file = root / "train.jsonl"
            validation_file = root / "validation.jsonl"
            statute_index.write_text(
                "".join(
                    json.dumps(
                        {
                            "year": 2026,
                            "chapter": "1",
                            "section": section,
                            "title": f"{section} Test",
                            "file_name": f"{section}.md",
                            "chunk_index": 0,
                            "text": f"Text for section {section}.",
                        }
                    )
                    + "\n"
                    for section in ("1.01", "1.02")
                ),
                encoding="utf-8",
            )
            policy_index.write_text(
                "".join(
                    json.dumps(
                        {
                            "source_file": f"{policy}.pdf",
                            "policy_number": policy,
                            "title": "Test Policy",
                            "page": page,
                            "chunk_index": 0,
                            "text": f"Policy {policy} text on page {page}.",
                        }
                    )
                    + "\n"
                    for policy in ("1101.7", "1128.27")
                    for page in (1, 2)
                ),
                encoding="utf-8",
            )

            prepare_grounded_corpus(
                statute_index,
                policy_index,
                train_file,
                validation_file,
                validation_fraction=0.5,
                seed=7,
            )
            policy_ids_by_split = []
            for path in (train_file, validation_file):
                policy_ids = set()
                for line in path.read_text(encoding="utf-8").splitlines():
                    user = json.loads(line)["messages"][1]["content"]
                    if "Source: Policy " in user:
                        policy_ids.add(
                            user.split("Source: Policy ", 1)[1].split(",", 1)[0]
                        )
                policy_ids_by_split.append(policy_ids)

            self.assertTrue(policy_ids_by_split[0].isdisjoint(policy_ids_by_split[1]))

    def test_case_analysis_returns_citations_and_unreviewed_status(self) -> None:
        chunk = CaseChunk(
            cluster_id=123,
            title="Example v. Police Department",
            court="Test Circuit",
            decision_date="2025-01-01",
            source="https://example.invalid/opinion/123/",
            file_name="example.txt",
            chunk_index=0,
            text="The court described an alleged excessive-force claim.",
            reviewed=False,
        )
        report = format_case_analysis(
            "excessive force",
            [(chunk, 1.25)],
        )

        self.assertIn("The court described an alleged excessive-force claim.", report)
        self.assertIn("Example v. Police Department", report)
        self.assertIn("unreviewed candidate", report)
        self.assertIn("not legal advice", report)

    def test_validate_chat_jsonl_rejects_missing_assistant_content(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            invalid_file = Path(temporary_directory) / "invalid.jsonl"
            invalid_file.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "Question"},
                            {"role": "assistant", "content": ""},
                        ]
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                validate_chat_jsonl(invalid_file)


if __name__ == "__main__":
    unittest.main()
