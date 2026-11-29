import tempfile
import unittest
from pathlib import Path

from granitesft.policy_rag import (
    PolicyChunk,
    chunk_text,
    format_evidence_answer,
    load_index,
    save_index,
    search_policy_chunks,
)


class PolicyRagTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
