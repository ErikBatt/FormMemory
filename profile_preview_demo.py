"""Seed a disposable fictional workspace and inspect the real UI with an offline matcher."""

from io import BytesIO
import json
import sys
from uuid import uuid4

from reportlab.pdfgen.canvas import Canvas

from ai_client import AIResult
from app import main as open_app
from app_workflow import APP_DATA, open_profile_registry
from document_assignment import DocumentAssignments
from document_ingestion import DocumentUpload
from knowledge_store import GroundedFact, StoredPage
from profile_ingestion import analyze_document
from semantic_concepts import concept_key


FORM_NAME = "blank-equipment-check.pdf"
FIELDS = {
    "asset": "Equipment identifier",
    "distance": "Operating distance (km)",
    "fee": "Service fee (USD per month)",
    "inspected": "Inspection date",
    "maintenance": "Maintenance contact",
    "operations": "Operations contact name",
}
PROFILES = (
    ("Workshop Station A", "station-a-record.pdf", ("0042-a", "870 km", "USD 45/month", "2026-01-09", "Rowan Hale", None)),
    ("Workshop Station B", "station-b-record.pdf", ("0098-B", "240 km", "USD 70/month", "2026-02-12", "Jamie Moss", "Rowan Hale")),
)
SHARED_ADDRESS = "101 Example Way, Demo Harbor"


def blank_form(path, fields=FIELDS):
    canvas = Canvas(str(path), pagesize=(612, 792))
    canvas.setTitle("Fictional equipment check")
    canvas.setFont("Helvetica-Bold", 18)
    canvas.drawString(56, 730, "Equipment check")
    canvas.setFont("Helvetica", 10)
    canvas.drawString(56, 707, "Fictional fixture for an offline FormMemory check")
    for index, (field, label) in enumerate(fields.items()):
        y = 663 - index * 62
        canvas.drawString(56, y, label)
        canvas.acroForm.textfield(name=field, tooltip=label, x=56, y=y-31, width=470, height=20,
                                   fieldFlags="required", maxlen=100)
    canvas.drawString(56, 70, "Signature (sign by hand if needed): ______________________________")
    canvas.showPage()
    canvas.save()


def seed_profiles(registry):
    profiles = []
    for name, filename, values in PROFILES:
        profile = registry.create_profile(name)
        profiles.append(profile)
        pairs = [(label, value) for label, value in zip(FIELDS.values(), values) if value is not None]
        lines = [f"{label}: {value}" for label, value in pairs]
        with registry.open_store(profile.profile_id) as store:
            document, _, claim = store.claim_document(filename, record_pdf(lines), retry_failed=False)
            store.complete_document(document, claim, [StoredPage(1, "\n".join(lines), "[]")],
                                    [GroundedFact(concept_key(label), value, 1, line, "text")
                                     for (label, value), line in zip(pairs, lines)], None, 0)
    return tuple(profiles)


def record_pdf(lines):
    output = BytesIO()
    canvas = Canvas(output)
    for index, line in enumerate(["Fictional equipment record", *lines]):
        canvas.drawString(56, 760 - index * 22, line)
    canvas.showPage()
    canvas.save()
    return output.getvalue()


class OfflineMatcher:
    def structured(self, prompt, _schema, *, instructions):
        payload = json.loads(prompt)
        fields = []
        for details in payload["fields"]:
            label = concept_key(details["label"])
            candidates = [fact for fact in payload["knowledge"] if fact["label"] == label]
            conflict = payload["unresolved_conflicts"].get(label)
            fields.append({"field_id": details["id"], "requested_fact": details["label"],
                           "fact_ids": conflict or [fact["id"] for fact in candidates],
                           "status": "conflict" if conflict else "supported" if candidates else "missing",
                           "source_label": label if len(candidates) == 1 else None,
                           "evidence": "competing" if conflict else "direct" if candidates else "none",
                           "memory": "temporary" if label == "inspection_date" else "durable"})
        return AIResult({"fields": fields}, None)


class OfflineExtractor:
    def structured(self, prompt, _schema, *, instructions):
        facts = []
        document_date = None
        for page in json.loads(prompt)["pages"]:
            for line in (*page["text"].splitlines(), *page["acroform_evidence"]):
                label, _, value = (part.strip() for part in line.partition(":"))
                if not (label and value):
                    continue
                details = {"page": page["page"], "quotation": line.strip(), "value": value}
                if label.casefold() == "document date":
                    document_date = details
                    continue
                kind = "identifier" if "identifier" in label.casefold() else "none"
                facts.append({**details, "label": label, "subject": "primary", "identity_kind": kind})
        return AIResult({"document_date": document_date, "facts": facts}, None)


def seed_assignment_preview(registry, root):
    service = DocumentAssignments(registry)
    for name, filename, values in PROFILES:
        profile = registry.create_profile(name)
        lines = ["Primary subject", f"Workshop address: {SHARED_ADDRESS}"]
        lines.extend(f"{label}: {value}" for label, value in zip(FIELDS.values(), values) if value is not None)
        document = analyze_document(OfflineExtractor(), DocumentUpload(filename, record_pdf(lines)))
        service.assign(document, profile.profile_id, workspace_id=registry.workspace_id)
    samples = {
        "station-a-followup.pdf": ["Primary subject", "Equipment identifier: 0042-a", "Operating pressure (kPa): 95 kPa"],
        "shared-address-note.pdf": ["Primary subject", f"Workshop address: {SHARED_ADDRESS}", "Maintenance interval: 40 hours"],
        "unlisted-equipment.pdf": ["Primary subject", "Equipment identifier: 0075-C", "Maintenance interval: 20 hours"],
    }
    for filename, lines in samples.items():
        (root / filename).write_bytes(record_pdf(lines))


def seed_workspace(*, assignments: bool = False) -> str:
    stage = "stage7m3" if assignments else "stage7m2"
    name = f"{stage}-preview-{uuid4().hex[:12]}"
    root = APP_DATA.parent / "profile-app" / name
    root.mkdir(parents=True, exist_ok=False)
    with open_profile_registry(name) as registry:
        if assignments:
            seed_assignment_preview(registry, root)
        else:
            seed_profiles(registry)
    blank_form(root / FORM_NAME)
    return name


if __name__ == "__main__":
    if sys.argv[1:] in (["--seed"], ["--seed-assignments"]):
        print(seed_workspace(assignments=sys.argv[1] == "--seed-assignments"))
    else:
        open_app(preview_matcher=OfflineMatcher(), preview_extractor=OfflineExtractor())
