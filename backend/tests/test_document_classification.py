"""Focused regression tests for text-based Indian card classification."""

from __future__ import annotations

import unittest

from backend.app.main import _ocr_quality, classify


def classify_text(text: str) -> list[str]:
    records = [{"text": line} for line in text.splitlines() if line.strip()]
    return classify(records)[0]


class DocumentClassificationTests(unittest.TestCase):
    def test_hindi_aadhaar_rights_tagline_identifies_aadhaar(self) -> None:
        self.assertEqual(classify_text("आम आदमी का अधिकार"), ["aadhaar"])

    def test_gift_cardholder_wording_identifies_payment_card(self) -> None:
        self.assertEqual(classify_text("VALUED CARDHOLDER\nVALID ONLY IN THE UNITED STATES"), ["payment_card"])

    def test_pan_heading_and_identifier_identify_pan(self) -> None:
        self.assertEqual(classify_text("Permanent Account Number Card\nFRIPR6424M"), ["pan"])

    def test_voter_heading_identifies_voter_id(self) -> None:
        self.assertEqual(classify_text("Election Commission of India\nElector's Name"), ["voter_id"])

    def test_driving_licence_heading_identifies_driving_licence(self) -> None:
        self.assertEqual(classify_text("Indian Union Driving Licence\nUP25 20210027628"), ["driving_license"])

    def test_identifier_only_aadhaar_read_is_marked_for_recovery(self) -> None:
        records = [
            {"text": "Government of India Unique Identification Authority"},
            {"text": "Aadhaar Number 1234 5678 9012"},
        ]
        _, weak, quality = _ocr_quality(records)
        self.assertTrue(weak)
        self.assertGreater(quality["secondary_fields_missing"], 0)

    def test_aadhaar_with_identifier_name_and_birth_date_passes_field_gate(self) -> None:
        records = [
            {"text": "Government of India Aadhaar"},
            {"text": "Aadhaar Number 1234 5678 9012"},
            {"text": "Name: Ravi Kumar"},
            {"text": "Date of Birth: 01/01/1990"},
        ]
        _, weak, quality = _ocr_quality(records)
        self.assertFalse(weak)
        self.assertEqual(quality["secondary_fields_missing"], 0)

    def test_repeated_numeric_hallucination_is_not_counted_as_useful_text(self) -> None:
        records = [{"text": "1994"} for _ in range(10)]
        _, weak, quality = _ocr_quality(records)
        self.assertTrue(weak)
        self.assertEqual(quality["useful_characters"], 0)
        self.assertGreater(quality["noise_percent"], 90)

    def test_fabricated_numbered_sequence_is_flagged_as_ocr_noise(self) -> None:
        records = [{"text": f"({index})"} for index in range(1, 16)]
        _, weak, quality = _ocr_quality(records)
        self.assertTrue(weak)
        self.assertEqual(quality["noise_lines"], 15)


if __name__ == "__main__":
    unittest.main()
