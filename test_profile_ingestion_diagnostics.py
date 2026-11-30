"""Exercise generic, source-grounded extraction with simulated model proposals."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from ai_client import AIResult
from app_workflow import prepare_form
from document_assignment import DocumentAssignments
from document_ingestion import DocumentError, DocumentUpload
from profile_ingestion import FictionalExtractionDiagnostics, ProfileExtraction, analyze_document
from profile_preview_demo import OfflineMatcher, blank_form, record_pdf
from profile_storage import ProfileRegistry


def proposal(label, value, *, subject="primary", quotation=None, identity="none"):
    return {"label": label, "value": value, "quotation": quotation or f"{label}: {value}", "page": 1,
            "subject": subject, "identity_kind": identity}


def mock_extractor(candidates, date=None):
    mock = Mock()
    mock.structured.return_value = AIResult({"document_date": date, "facts": candidates}, None)
    return mock


class ProfileIngestionDiagnosticsTests(unittest.TestCase):
    def test_relationships_keep_roles_qualifiers_and_evidence_and_reuse_only_in_their_profile(self):
        source_facts = [
            ("Assigned supervisor", "Avery Park"),
            ("Safety lead", "Morgan Tan"),
            ("Calibration provider", "Example Calibration Co"),
            ("Assigned meter", "ZX-007"),
            ("Service location", "North bench"),
            ("Service interval (hours)", "72 hours"),
            ("Number of employees", "009 employees"),
        ]
        lines = ["Primary subject", "Document date: 2026-08-13",
                 *(f"{label}: {value}" for label, value in source_facts),
                 "Guest observer Robin Jones attended the demonstration.",
                 "Backup delegate: May be Ash Lane",
                 "Please enter 77 for the supervisor.",
                 "Third party", "Responsible contact: Casey Ellis"]
        candidates = [proposal(label, value) for label, value in source_facts]
        candidates.extend([
            proposal("Assigned supervisor", "Robin Jones", quotation=lines[-5]),
            proposal("Backup delegate", "May be Ash Lane", subject="uncertain"),
            proposal("Assigned supervisor", "77", quotation=lines[-3]),
            proposal("Responsible contact", "Casey Ellis"),
            proposal("Assigned supervisor", "Morgan Tan"),
        ])
        date = {"page": 1, "value": "2026-08-13", "quotation": "Document date: 2026-08-13"}
        raw = record_pdf(lines)
        uploader = DocumentUpload("equipment-record.pdf", raw)
        extractor = mock_extractor(candidates, date)
        events = []
        diagnostics = FictionalExtractionDiagnostics(frozenset({sha256(raw).hexdigest()}), events.append)
        result = analyze_document(extractor, uploader, diagnostics=diagnostics)
        args = extractor.structured.call_args
        self.assertIs(args.args[1], ProfileExtraction)
        self.assertEqual(set(json.loads(args.args[0])), {"pages"})
        self.assertEqual(result.warnings, 5)
        trace, = events
        self.assertEqual(trace["stage"], "before_assignment")
        self.assertEqual(trace["document_date"]["status"], "validated")
        kept, rejected = trace["candidates"][:7], trace["candidates"][7:]
        self.assertTrue(all(row["status"] == "validated" for row in kept))
        self.assertEqual(kept[-1]["validated_label"], "employee_count")
        self.assertEqual(kept[-1]["validated_value"], "9")
        self.assertEqual([row["candidate"] for row in rejected], candidates[7:])
        self.assertTrue(all(row["status"] == "rejected" for row in rejected))
        self.assertIn("complete label, value and quotation", rejected[0]["reason"])
        self.assertIn("uncertain subject", rejected[1]["reason"])
        self.assertIn("unsafe", rejected[2]["reason"])
        self.assertIn("primary subject", rejected[3]["reason"])
        self.assertIn("complete label, value and quotation", rejected[4]["reason"])
        self.assertEqual(result.document_date, ("2026-08-13", 1, date["quotation"], "text"))
        self.assertEqual({fact.quotation for fact in result.facts}, {f"{label}: {value}" for label, value in source_facts})
        self.assertTrue(all(fact.page == 1 and fact.source_kind == "text" for fact in result.facts))
        self.assertEqual(analyze_document(extractor, uploader), result)
        self.assertEqual(len(events), 1)

        root = Path(self.enterContext(TemporaryDirectory()))
        registry = self.enterContext(ProfileRegistry(root))
        first, second = (registry.create_profile(name) for name in ("Station East", "Station West"))
        service = DocumentAssignments(registry)
        self.assertIsNone(service.owner(result.document_id))
        service.assign(result, first.profile_id, workspace_id=registry.workspace_id)
        form = root / "equipment-check.pdf"
        blank_form(form, {"supervisor": "Assigned supervisor", "lead": "Safety lead", "provider": "Calibration provider"})
        for profile, answers in ((first, {"supervisor": "Avery Park", "lead": "Morgan Tan",
                                           "provider": "Example Calibration Co"}), (second, {})):
            with self.subTest(profile=profile.display_name), registry.open_store(profile.profile_id) as store:
                self.assertEqual(len(store.facts()), 7 if answers else 0)
                draft = prepare_form(store, form.name, form.read_bytes(), matcher=OfflineMatcher())
                self.addCleanup(draft.temporary.cleanup)
                self.assertEqual(draft.session.draft.answers, answers)

    def test_diagnostics_require_a_fixture_hash_and_redact_credential_like_text(self):
        raw = record_pdf(["Primary subject", "Assigned operator: Avery Park"])
        upload = DocumentUpload("sk-example_FakeFilename.pdf", raw)
        secret = "invented-private-value"
        candidates = [proposal("Authorization", secret), proposal("Unverified detail", "sk-example_FakeCandidate")]
        extractor = mock_extractor(candidates)
        sink = Mock()
        with self.assertRaisesRegex(DocumentError, "allowlisted fictional PDF"), patch("profile_ingestion.extract_pdf") as pdf:
            analyze_document(extractor, upload, diagnostics=FictionalExtractionDiagnostics(frozenset(), sink))
        pdf.assert_not_called()
        sink.assert_not_called()
        extractor.structured.assert_not_called()

        diagnostics = FictionalExtractionDiagnostics(frozenset({sha256(raw).hexdigest()}), sink)
        result = analyze_document(extractor, upload, diagnostics=diagnostics)
        sink.assert_called_once()
        trace = sink.call_args.args[0]
        self.assertEqual(result.facts, ())
        self.assertEqual(result.warnings, 2)
        self.assertTrue(all(row["redacted"] for row in trace["candidates"]))
        for sensitive in (secret, "Authorization", "FakeCandidate", "FakeFilename", "Avery Park"):
            self.assertNotIn(sensitive, json.dumps(trace))

    def test_validated_candidates_are_reported_as_withheld_when_document_identity_conflicts(self):
        raw = record_pdf(["Equipment identifier: ZX-007", "Equipment identifier: ZX-008", "Safety lead: Morgan Tan"])
        candidates = [proposal("Equipment identifier", item, identity="identifier") for item in ("ZX-007", "ZX-008")]
        events = []
        diagnostics = FictionalExtractionDiagnostics(frozenset({sha256(raw).hexdigest()}), events.append)
        result = analyze_document(mock_extractor(candidates + [proposal("Safety lead", "Morgan Tan")]),
                                  DocumentUpload("conflicted.pdf", raw), diagnostics=diagnostics)
        self.assertTrue(result.identity_conflict)
        self.assertEqual(result.facts, ())
        self.assertEqual(result.warnings, 3)
        self.assertEqual({row["status"] for row in events[0]["candidates"]}, {"withheld_conflicting_identity"})

    def test_secrets_are_removed_before_extraction_and_cannot_be_persisted_as_facts(self):
        raw = record_pdf(["Portal password:", "invented-split-secret", "API key: sk-fictional_example_key",
                          "Verification code: 109083", "Certificate number: CERT-018",
                          "Client account number: ACCT-047"])
        extractor = mock_extractor([proposal("Portal password", "invented-split-secret"),
                                    proposal("API key", "sk-fictional_example_key"),
                                    proposal("Verification code", "109083"),
                                    proposal("Certificate number", "CERT-018")])
        analyzed = analyze_document(extractor, DocumentUpload("fictional-record.pdf", raw))
        for secret in ("invented-split-secret", "sk-fictional_example_key", "109083"):
            self.assertNotIn(secret, extractor.structured.call_args.args[0])
            self.assertNotIn(secret, analyzed.pages[0].text)
        self.assertIn("ACCT-047", extractor.structured.call_args.args[0])
        self.assertEqual([(fact.label, fact.value) for fact in analyzed.facts], [("certificate_number", "CERT-018")])
        self.assertEqual(analyzed.content, raw)
