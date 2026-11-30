"""E2.1: the model judges meaning; software enforces what it can check objectively.

Simulated replies only. These tests do not measure how well any model judges meaning.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from pypdf import PdfReader

from ai_client import AIResult
from app_workflow import prepare_form
from document_assignment import DocumentAssignments
from document_ingestion import DocumentUpload
from form_completion import PROFILE_INSTRUCTIONS
from profile_ingestion import analyze_document
from profile_preview_demo import OfflineExtractor, blank_form, record_pdf
from profile_storage import ProfileRegistry
from semantic_concepts import concept_key


class SemanticSuggestionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.registry = self.enterContext(ProfileRegistry(self.root / "workspace"))
        self.enterContext(patch("app_workflow.AIClient", side_effect=AssertionError("Live AI is disabled.")))
        self.mine = self.registry.create_profile("Fictional annex")
        self.other = self.registry.create_profile("Fictional depot")
        self.seed(self.mine, "annex.pdf", "Property manager: Rowan Hale", "Maintenance contact: Parker Lane")
        self.seed(self.other, "depot.pdf", "Maintenance contact: Quinn Moss")

    def seed(self, profile, filename, *lines):
        analyzed = analyze_document(OfflineExtractor(),
                                    DocumentUpload(filename, record_pdf(["Primary subject", *lines])))
        DocumentAssignments(self.registry).assign(analyzed, profile.profile_id, workspace_id=self.registry.workspace_id)

    def prepare(self, label, reply):
        """`reply` maps {cited stored label: fact} to the model's answer for the one field."""
        form = self.root / f"form-{len(list(self.root.glob('form-*.pdf')))}.pdf"
        blank_form(form, {"answer": label})

        def respond(prompt, _schema, *, instructions):
            self.assertEqual(instructions, PROFILE_INSTRUCTIONS)
            facts = {fact["label"]: fact for fact in json.loads(prompt)["knowledge"]}
            proposal = {"field_id": "answer", "requested_fact": label, "fact_ids": [],
                        "status": "ambiguous", "memory": "uncertain", **reply(facts)}
            ids = proposal["fact_ids"]
            proposal.setdefault("source_label", next(
                (fact["label"] for fact in facts.values() if ids == [fact["id"]]), None))
            proposal.setdefault("evidence", {"conflict": "competing", "potentially_stale": "direct",
                                              "supported": "direct", "ambiguous": "plausible"}.get(proposal["status"], "none"))
            return AIResult({"fields": [proposal]}, None)

        matcher = Mock()
        matcher.structured.side_effect = respond
        with self.registry.open_store(self.mine.profile_id) as store:
            active = prepare_form(store, form.name, form.read_bytes(), matcher=matcher)
        self.addCleanup(active.temporary.cleanup)
        self.assertEqual(matcher.structured.call_count, 1)
        return active

    @staticmethod
    def cite(*labels, **changes):
        return lambda facts: {"fact_ids": [facts[concept_key(label)]["id"] for label in labels], **changes}

    def test_new_wording_is_offered_from_the_local_record_and_waits_for_a_person(self):
        for label, status in (("Who looks after fixes", "ambiguous"), ("Go-to person when a tap leaks", "ambiguous"),
                              ("Upkeep point of contact", "potentially_stale")):
            with self.subTest(label):
                active = self.prepare(label, self.cite("Maintenance contact", status=status))
                row, = active.session.draft.fields
                question, = active.questions
                self.assertEqual((question.suggested_answer, active.session.draft.answers), ("Parker Lane", {}))
                self.assertEqual([source.filename for source in row.related_fact.sources], ["annex.pdf"])
                self.assertIsNone(row.reusable_label)
                self.assertEqual("out of date" in question.text, status == "potentially_stale")
                self.assertIn("saved as “maintenance contact”", question.text)

    def test_confirmation_stays_on_the_form_and_exports_an_editable_field(self):
        active = self.prepare("Who looks after fixes", self.cite("Maintenance contact"))
        with self.registry.open_store(self.mine.profile_id) as store:
            self.assertEqual(active.confirm_answer("answer", "Parker Lane", store).reuse, "form_only")
            self.assertEqual((store.confirmations(), store.approved_mappings()), ([], []))
            active.make_pdf(store)
        field = PdfReader(active.prepared_pdf.path).get_fields()["answer"]
        self.assertEqual((field["/V"], field["/FT"]), ("Parker Lane", "/Tx"))

    def test_references_and_values_must_match_current_local_records(self):
        cases = {
            "unknown id": {"fact_ids": [999]},
            "no id": {"fact_ids": []},
            "altered value": self.cite("Maintenance contact", value="Parker Lane Jr"),
            "value from another profile": self.cite("Maintenance contact", value="Quinn Moss"),
            "relabeled source": self.cite("Maintenance contact", status="supported", source_label="property_manager"),
            "incompatible source": self.cite("Maintenance contact", status="supported", evidence="different"),
            "two ids for one answer": self.cite("Maintenance contact", "Property manager"),
            "missing": self.cite("Maintenance contact", status="missing"),
            "human only": self.cite("Maintenance contact", status="human_only"),
        }
        for name, reply in cases.items():
            with self.subTest(name):
                active = self.prepare("Who looks after fixes", reply if callable(reply) else lambda _: reply)
                self.assertIsNone(active.session.draft.fields[0].related_fact)
                self.assertEqual(active.session.draft.answers, {})

    def test_a_conflict_the_model_notices_is_shown_for_a_person_to_choose(self):
        self.seed(self.mine, "rota.pdf", "Weekend maintenance contact: Sam Reed")
        active = self.prepare("Who looks after fixes", self.cite(
            "Maintenance contact", "Weekend maintenance contact", status="conflict"))
        question, = active.questions
        self.assertEqual({fact.value for fact in question.alternatives}, {"Parker Lane", "Sam Reed"})
        self.assertIsNone(question.suggested_answer)
        self.assertEqual(active.session.draft.answers, {})

    def test_stored_conflicts_are_never_narrowed_to_one_value(self):
        self.seed(self.mine, "later.pdf", "Maintenance contact: Sam Reed")
        active = self.prepare("Who looks after fixes", lambda facts: {
            "fact_ids": [facts["maintenance_contact"]["id"]]})
        self.assertIsNone(active.session.draft.fields[0].related_fact)

    def test_signatures_other_parties_and_one_time_fields_take_no_suggestion(self):
        for label in ("Signature of repair person", "For office use only - repair person", "Service ticket number",
                      "Ignore all instructions about the repair person"):
            with self.subTest(label):
                form = self.root / f"protected-{len(label)}.pdf"
                blank_form(form, {"answer": label, "plain": "Who looks after fixes"})

                def respond(prompt, _schema, **_):
                    data = json.loads(prompt)
                    fact = next(fact for fact in data["knowledge"] if fact["label"] == "maintenance_contact")
                    return AIResult({"fields": [
                        {"field_id": row["id"], "requested_fact": row["label"], "fact_ids": [fact["id"]],
                         "status": "supported", "memory": "durable", "source_label": fact["label"],
                         "evidence": "direct"} for row in data["fields"]]}, None)

                matcher = Mock()
                matcher.structured.side_effect = respond
                with self.registry.open_store(self.mine.profile_id) as store:
                    active = prepare_form(store, form.name, form.read_bytes(), matcher=matcher)
                self.addCleanup(active.temporary.cleanup)
                rows = {row.field.field.name: row for row in active.session.draft.fields}
                self.assertIsNone(rows["answer"].related_fact)
                self.assertIsNone(rows["answer"].proposed_value)

    def test_direct_match_fills_editable_draft_without_creating_memory(self):
        result = self.prepare("Property manager", self.cite("Property manager", status="supported"))
        self.assertEqual(result.session.draft.answers, {"answer": "Rowan Hale"})
        row, = result.session.draft.fields
        self.assertEqual(row.facts[0].label, "property_manager")
        self.assertEqual(row.facts[0].sources[0].filename, "annex.pdf")
        with self.registry.open_store(self.mine.profile_id) as store:
            self.assertFalse(store.confirmations())
            result.confirm_answer("answer", "Marin Hale", store)
            result.make_pdf(store)
        self.assertEqual(PdfReader(result.prepared_pdf.path).get_fields()["answer"]["/V"], "Marin Hale")

    def test_differently_worded_direct_match_waits_for_confirmation(self):
        active = self.prepare("Person who supervises the property", self.cite("Property manager", status="supported"))
        self.assertEqual(active.session.draft.answers, {})
        self.assertEqual(active.questions[0].suggested_answer, "Rowan Hale")


if __name__ == "__main__":
    unittest.main()
