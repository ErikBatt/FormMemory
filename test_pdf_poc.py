"""Test the Stage 2A proof and export the inspection copy when run directly."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from pypdf import PdfReader, PdfWriter
from pypdf.generic import ContentStream
from streamlit.testing.v1 import AppTest

from pdf_forms import PdfFormError, UnsupportedPdfError, fill_pdf, has_fillable_text_fields, inspect_pdf


ROOT = Path(__file__).resolve().parent
BLANK = ROOT / "samples" / "vendor_registration_blank.pdf"
COMPLETED = ROOT / "output" / "pdf" / "vendor_registration_completed.pdf"
DEMO_VALUES = {
    "registered_company_name": "Cedar Valley Property Services LLC",
    "dba": "Cedar Valley Property Services",
    "business_address": "100 Example Way, Suite 200, Demo Harbor, WA 00000 (fictional)",
    "state_of_registration": "Washington",
    "contact_person": "Daniel Mercer",
    "telephone": "(253) 555-0142",
    "email": "office@cedarvalley.example",
    "year_established": "2019",
    "employee_count": "12",
    "services": "Commercial cleaning and property maintenance",
}


def widgets(page):
    return {
        widget["/T"]: widget
        for reference in page["/Annots"]
        if (widget := reference.get_object()).get("/Subtype") == "/Widget"
    }


def export_completed_example(destination: Path = COMPLETED) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    # A sibling file inherits the export folder's permissions before it is renamed.
    staged = destination.with_name(f".{destination.stem}-{uuid4().hex}.pdf")
    fill_pdf(BLANK, staged, DEMO_VALUES)
    try:
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


class PdfProofTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.workspace = Path(workspace.name)
        self.completed = self.workspace / "completed.pdf"

    def test_blank_fixture(self):
        self.assertTrue(has_fillable_text_fields(BLANK))
        fields = {field.name: field for field in inspect_pdf(BLANK)}
        self.assertEqual(set(fields), set(DEMO_VALUES) | {"secondary_contact"})
        for field in fields.values():
            self.assertEqual(field.field_type, "/Tx")
            self.assertTrue(field.fillable)
            self.assertIn(field.value, (None, ""))

    def test_export_preserves_source_layout_and_signature(self):
        original = BLANK.read_bytes()
        self.assertEqual(fill_pdf(BLANK, self.completed, DEMO_VALUES), self.completed)
        self.assertEqual(BLANK.read_bytes(), original)
        blank = PdfReader(BLANK)
        completed = PdfReader(self.completed)
        self.assertEqual(len(blank.pages), 1)
        self.assertEqual(len(completed.pages), 1)
        before, after = blank.pages[0], completed.pages[0]
        self.assertEqual(after.mediabox, before.mediabox)
        self.assertEqual(after.cropbox, before.cropbox)
        self.assertEqual(after.rotation, before.rotation)
        self.assertEqual(after.get_contents().get_data(), before.get_contents().get_data())
        self.assertIn("Authorized representative signature", after.extract_text())
        self.assertFalse(bool(completed.root_object["/AcroForm"]["/NeedAppearances"].value))

        fields = completed.get_fields()
        before_widgets, after_widgets = widgets(before), widgets(after)
        self.assertEqual(set(fields), set(after_widgets))
        self.assertEqual(set(before_widgets), set(after_widgets))
        self.assertEqual({field.name: field.value for field in inspect_pdf(self.completed)}, DEMO_VALUES | {"secondary_contact": ""})
        for name, widget in after_widgets.items():
            with self.subTest(field=name):
                self.assertEqual(widget["/Rect"], before_widgets[name]["/Rect"])
                self.assertEqual(widget.get("/V"), fields[name].get("/V"))
                normal = widget["/AP"]["/N"]
                if name in DEMO_VALUES:
                    self.assertEqual(fields[name]["/V"], DEMO_VALUES[name])
                    self.assertGreater(len(normal.get_data()), 0)
                    drawn_strings = [str(operands[0]) for operands, operator in ContentStream(normal, completed).operations if operator == b"Tj"]
                    self.assertIn(DEMO_VALUES[name], drawn_strings)
                else:
                    self.assertIn(fields[name].get("/V"), (None, ""))
                    self.assertEqual(normal.get_data(), before_widgets[name]["/AP"]["/N"].get_data())

    def test_partial_update_preserves_existing_and_shared_blank_appearances(self):
        existing = self.workspace / "existing.pdf"
        fill_pdf(BLANK, existing, {"email": "already-entered@example.test"})
        fill_pdf(existing, self.completed, {"telephone": DEMO_VALUES["telephone"]})
        before = widgets(PdfReader(existing).pages[0])
        after = widgets(PdfReader(self.completed).pages[0])
        for name in before.keys() - {"telephone"}:
            self.assertEqual(after[name]["/V"], before[name]["/V"])
            self.assertEqual(after[name]["/AP"]["/N"].get_data(), before[name]["/AP"]["/N"].get_data())
        self.assertEqual(after["telephone"]["/V"], DEMO_VALUES["telephone"])

    def test_unsupported_and_malformed_pdfs(self):
        flat = self.workspace / "flat.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        writer.write(flat)
        self.assertFalse(has_fillable_text_fields(flat))
        with self.assertRaisesRegex(UnsupportedPdfError, "no AcroForm"):
            fill_pdf(flat, self.completed, DEMO_VALUES)

        malformed = self.workspace / "malformed.pdf"
        malformed.write_bytes(b"%PDF-1.7\nA deliberately truncated fictional test file.\n")
        with self.assertRaisesRegex(PdfFormError, "malformed or incomplete"):
            has_fillable_text_fields(malformed)
        with self.assertRaisesRegex(PdfFormError, "malformed or incomplete"):
            fill_pdf(malformed, self.completed, DEMO_VALUES)
        self.assertFalse(self.completed.exists())

    def test_invalid_values_and_existing_destination(self):
        with self.assertRaisesRegex(PdfFormError, "no field named 'signature'"):
            fill_pdf(BLANK, self.completed, {"signature": "Do not write this"})
        with self.assertRaisesRegex(PdfFormError, "at most 4 characters"):
            fill_pdf(BLANK, self.completed, {"year_established": "02019"})
        with self.assertRaisesRegex(PdfFormError, "accepts one line"):
            fill_pdf(BLANK, self.completed, {"contact_person": "Two\nlines"})
        self.assertFalse(self.completed.exists())

        original = BLANK.read_bytes()
        with self.assertRaisesRegex(PdfFormError, "already exists"):
            fill_pdf(BLANK, BLANK, DEMO_VALUES)
        self.assertEqual(BLANK.read_bytes(), original)

    def test_streamlit_regression(self):
        with patch("app_workflow.APP_DATA", self.completed.parent / "app-data"), \
                patch.dict("os.environ", {"FORMMEMORY_LEGACY_MODE": "1", "FORMMEMORY_WORKSPACE": "regression",
                                          "FORMMEMORY_BUSINESS_NAME": "Test business"}), \
                patch("app_workflow.AIClient") as client:
            app = AppTest.from_file(str(ROOT / "app.py")).run()
        self.assertFalse(app.exception)
        self.assertEqual([title.value for title in app.title], ["FormMemory"])
        tagline = "Upload what you already have. Complete what you need."
        self.assertIn(tagline, [line.value for line in app.markdown])
        self.assertNotIn(tagline, [line.value for line in app.subheader])
        self.assertEqual([line.value for line in app.subheader][-2:], ["Existing documents", "Forms to complete"])
        client.assert_not_called()

    def test_example_export_creates_file_in_destination_directory(self):
        self.completed.write_bytes(b"Previous generated example")
        with patch(f"{__name__}.fill_pdf", wraps=fill_pdf) as fill:
            export_completed_example(self.completed)
        self.assertEqual(fill.call_args.args[1].parent, self.completed.parent)
        self.assertEqual(list(self.workspace.iterdir()), [self.completed])
        self.assertEqual(PdfReader(self.completed).get_fields()["dba"]["/V"], DEMO_VALUES["dba"])


if __name__ == "__main__":
    if not unittest.main(exit=False).result.wasSuccessful():
        raise SystemExit(1)
    export_completed_example()
    print(f"Completed example saved to {COMPLETED}")
