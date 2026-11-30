"""Inspect and fill ordinary AcroForm text fields without changing the source PDF."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re

from pypdf import PdfReader, PdfWriter
from pypdf.constants import AnnotationFlag, FieldDictionaryAttributes
from pypdf.errors import PyPdfError
from pypdf.generic import ArrayObject, DictionaryObject, NameObject, NullObject, StreamObject


class PdfFormError(ValueError):
    """The PDF or requested update could not be processed."""


class UnsupportedPdfError(PdfFormError):
    """The document uses features outside the supported text-form scope."""


@dataclass(frozen=True)
class PdfField:
    name: str
    field_type: str
    value: str | tuple[str, ...] | None
    fillable: bool


@dataclass(frozen=True)
class FormFieldDetails:
    field: PdfField
    label: str
    printed_label: str | None
    requiredness: str
    pages: tuple[int, ...]
    nearby_text: tuple[str, ...]
    max_length: int | None
    multiline: bool


@dataclass(frozen=True)
class FormInspection:
    fields: tuple[FormFieldDetails, ...]
    page_text: tuple[str, ...]


_PdfFlags = FieldDictionaryAttributes.FfBits
_SPECIAL_TEXT = (
    _PdfFlags.ReadOnly | _PdfFlags.Password | _PdfFlags.FileSelect | _PdfFlags.Comb | _PdfFlags.RichText
)
_UNEDITABLE_WIDGET = (
    AnnotationFlag.HIDDEN | AnnotationFlag.INVISIBLE | AnnotationFlag.NO_VIEW | AnnotationFlag.READ_ONLY
)
_PDF_ERRORS = (
    PyPdfError, ValueError, TypeError, KeyError, AttributeError, IndexError, RecursionError, OverflowError,
)


def _read_pdf(source: Path) -> PdfReader:
    try:
        reader = PdfReader(source, strict=True)
        if reader.is_encrypted:
            raise UnsupportedPdfError("Encrypted PDFs are unsupported. Use an unencrypted AcroForm PDF.")
        return reader
    except OSError as exc:
        raise PdfFormError(f"Could not open the PDF '{source.name}'.") from exc
    except PyPdfError as exc:
        raise PdfFormError("Could not read this PDF. The file may be malformed or incomplete.") from exc


def _page_widgets(page):
    for reference in page.get("/Annots", ArrayObject()).get_object():
        widget = reference.get_object()
        if widget.get("/Subtype") == "/Widget":
            field = widget if "/FT" in widget and "/T" in widget else widget.get("/Parent")
            yield widget, field.get_object() if field is not None else None


def _form_fields(pdf):
    """Pair canonical fields with their page widgets and identify unsafe targets."""
    acroform = pdf.root_object.get("/AcroForm")
    if acroform is None or isinstance(acroform.get_object(), NullObject):
        raise UnsupportedPdfError("This PDF has no AcroForm. Use a PDF with fillable text fields.")
    if "/XFA" in acroform.get_object():
        raise UnsupportedPdfError("XFA forms are unsupported. Use a standard AcroForm PDF.")

    fields = {name: field.indirect_reference.get_object() for name, field in (pdf.get_fields() or {}).items()}
    names_by_id = {id(field): name for name, field in fields.items()}
    widgets = defaultdict(list)
    aliases = defaultdict(set)
    for page in pdf.pages:
        for widget, owner in _page_widgets(page):
            name = names_by_id.get(id(owner))
            if name is None:
                raise UnsupportedPdfError("A form control has no unique matching AcroForm field. Use another copy of the form.")
            aliases[owner.get("/T")].add(id(owner))
            widgets[name].append(widget)

    result = {}
    for name, field in fields.items():
        field_type = field.get_inherited("/FT")
        if field_type is None:
            continue  # A field group can have a name without holding a value.
        value = field.get_inherited("/V")
        if value is None or isinstance(value, NullObject):
            value = None
        elif isinstance(value, ArrayObject):
            value = tuple(str(item.get_object()) for item in value)
        else:
            value = "Signed" if field_type == "/Sig" else str(value)
        fillable = (
            field.get("/FT") == "/Tx"
            and not field.get_inherited("/Ff", 0) & _SPECIAL_TEXT
            and bool(widgets[name])
            and aliases[name] <= {id(field)}
            and all(not (widget.get("/F", 0) & _UNEDITABLE_WIDGET) for widget in widgets[name])
            and all(widget is field or "/V" not in widget for widget in widgets[name])
        )
        result[name] = PdfField(name, str(field_type), value, fillable)
    return result, fields, widgets


def inspect_pdf(source: str | Path) -> list[PdfField]:
    """List field names, PDF types, current values and whether each can be filled."""
    try:
        fields, _, _ = _form_fields(_read_pdf(Path(source)))
        return list(fields.values())
    except PdfFormError:
        raise
    except _PDF_ERRORS as exc:
        raise PdfFormError("Could not inspect this PDF. Its form structure may be malformed.") from exc


_REQUIRED_LEGEND = re.compile(r"(?:\*[^.\n]{0,30}\brequired\b|\brequired\b[^.\n]{0,30}\*)", re.I)
_OFFICE_HEADING = re.compile(r"(?:(?:for )?(?:office|official|agency|issuer|staff|internal) use only|"
                             r"for (?:office|official|agency|issuer) use)\s*[:\-]?", re.I)


def _printed_context(page):
    fragments = []

    def visit(text, cm, tm, *_):
        label = " ".join(text.split())
        if label:
            x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
            y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
            fragments.append((x, y, label[:300]))

    text = page.extract_text(visitor_text=visit) or ""
    return text[:8000], fragments if not page.rotation else []


def inspect_form(source: str | Path) -> FormInspection:
    """Return logical fields and best-effort nearby printed text for draft review."""
    try:
        reader = _read_pdf(Path(source))
        fields, definitions, _ = _form_fields(reader)
        if any(field.field_type == "/Sig" and field.value is not None for field in fields.values()):
            raise UnsupportedPdfError("This PDF is digitally signed. Use an unsigned copy.")
        if len(reader.pages) > 50 or len(fields) > 100:
            raise UnsupportedPdfError("Draft review supports up to 50 pages and 100 fields.")
        owner_names = {id(owner): name for name, owner in definitions.items()}
        locations = defaultdict(list)
        page_text = []
        for number, page in enumerate(reader.pages, 1):
            text, fragments = _printed_context(page)
            page_text.append(text)
            office_headings = [(y, label) for _, y, label in fragments if _OFFICE_HEADING.fullmatch(label)]
            for widget, owner in _page_widgets(page):
                left, bottom, right, top = map(float, widget["/Rect"])
                nearby = sorted((abs(y - top), abs(x - left), label)
                                for x, y, label in fragments if left - 12 <= x < right and bottom - 27 <= y <= top + 42)
                label_candidates = sorted((y - top, abs(x - left), label)
                                          for x, y, label in fragments if abs(x - left) <= 24 and 1 <= y - top <= 18)
                printed = label_candidates[0][2] if label_candidates else None
                context = tuple(item[2] for item in nearby[:4])
                for heading_y, heading in office_headings:
                    if top < heading_y:
                        context = (heading, *context)
                        break
                locations[owner_names[id(owner)]].append((number, printed, context))

        detailed = []
        for name, field in fields.items():
            owner = definitions[name]
            flags = owner.get_inherited("/Ff", 0)
            locs = locations[name]
            numbers = tuple(dict.fromkeys(number for number, _, _ in locs))
            printed_labels = tuple(dict.fromkeys(label for _, label, _ in locs if label))
            printed = printed_labels[0] if len(printed_labels) == 1 else None
            tooltip = str(owner.get_inherited("/TU") or "").strip()
            label = tooltip or printed or name
            own_text = " ".join((tooltip, *printed_labels))
            optional = bool(re.search(r"\boptional\b|\bnot required\b", own_text, re.I))
            required = bool(flags & _PdfFlags.Required) or bool(re.search(r"(?<!not )\brequired\b", own_text, re.I))
            required |= any(label.endswith("*") and _REQUIRED_LEGEND.search(page_text[number - 1])
                            for number, label, _ in locs if label)
            requiredness = "required" if required and not optional else "optional" if optional and not required else "unknown"
            max_length = owner.get_inherited("/MaxLen")
            detailed.append(FormFieldDetails(
                field, label[:300], printed, requiredness, numbers,
                tuple(dict.fromkeys(line for _, _, lines in locs for line in lines))[:8],
                int(max_length) if max_length else None, bool(flags & _PdfFlags.Multiline),
            ))
        return FormInspection(tuple(detailed), tuple(page_text))
    except PdfFormError:
        raise
    except _PDF_ERRORS as exc:
        raise PdfFormError("Could not read the form fields or their printed context.") from exc


def has_fillable_text_fields(source: str | Path) -> bool:
    """Return False for unsupported forms and raise PdfFormError for unreadable files."""
    try:
        fields = inspect_pdf(source)
    except UnsupportedPdfError:
        return False
    return any(field.fillable for field in fields) and not any(
        field.field_type == "/Sig" and field.value is not None for field in fields
    )


def _mark_draft(writer: PdfWriter, unresolved_required: int | None = None) -> None:
    from reportlab.pdfgen.canvas import Canvas

    label = "DRAFT - HUMAN REVIEW REQUIRED"
    if unresolved_required:
        label += f" | UNRESOLVED REQUIRED FIELDS: {unresolved_required}"
    band_height = 26
    for page in writer.pages:
        crop = page.cropbox
        width, top = float(crop.width), float(crop.top)
        layer = BytesIO()
        canvas = Canvas(layer, pagesize=(width, band_height))
        canvas.setFillColorRGB(1, 0.92, 0.75)
        canvas.rect(0, 0, width, band_height, fill=1, stroke=0)
        canvas.setFillColorRGB(0.34, 0.15, 0.04)
        canvas.setFont("Helvetica-Bold", min(11, width / (len(label) * 0.67)))
        canvas.drawCentredString(width / 2, 9, label)
        canvas.showPage()
        canvas.save()
        layer.seek(0)
        # A separate band is visible even when widgets have opaque backgrounds.
        page.mediabox.upper_right = (page.mediabox.right, max(float(page.mediabox.top), top + band_height))
        crop.upper_right = (crop.right, top + band_height)
        page.merge_translated_page(PdfReader(layer).pages[0], float(crop.left), top)


def fill_pdf(source: str | Path, destination: str | Path, values: Mapping[str, str], *, draft: bool = False,
             preserve_existing: bool = False, unresolved_required: int | None = None) -> Path:
    """Write a new interactive PDF. The destination must be a new path."""
    destination = Path(destination)
    try:
        writer = PdfWriter(clone_from=_read_pdf(Path(source)))
        fields, definitions, widgets = _form_fields(writer)
        if any(field.field_type == "/Sig" and field.value is not None for field in fields.values()):
            raise UnsupportedPdfError("This PDF is digitally signed. Use an unsigned copy.")
        if not any(field.fillable for field in fields.values()):
            raise UnsupportedPdfError("This PDF has no supported editable AcroForm text fields.")
        if not values and not draft:
            raise PdfFormError("Supply at least one text field and value to export.")

        for name, value in values.items():
            if name not in fields:
                raise PdfFormError(f"The PDF has no field named '{name}'.")
            if not fields[name].fillable:
                raise UnsupportedPdfError(f"'{name}' is not a supported editable text field.")
            if (draft or preserve_existing) and fields[name].value not in (None, "", ()):
                raise PdfFormError(f"'{name}' already contains a value. Review export leaves the original answer in place.")
            if not isinstance(value, str):
                raise PdfFormError(f"Supply text for '{name}', including numbers written as text.")
            max_length = definitions[name].get_inherited("/MaxLen")
            if max_length and len(value) > max_length:
                raise PdfFormError(f"'{name}' accepts at most {max_length} characters.")
            field_flags = definitions[name].get_inherited("/Ff", 0)
            if ("\n" in value or "\r" in value) and not field_flags & _PdfFlags.Multiline:
                raise PdfFormError(f"'{name}' accepts one line of text.")

        for name in values:
            for widget in widgets[name]:
                if "/AP" in widget:
                    # A blank appearance can be shared with widgets that must stay untouched.
                    appearance = DictionaryObject(widget["/AP"])
                    appearance.pop("/N", None)
                    widget[NameObject("/AP")] = appearance
        if values:
            writer.update_page_form_field_values(None, values, auto_regenerate=False)
        for name, expected in values.items():
            if definitions[name].get("/V") != expected:
                raise PdfFormError(f"Could not save the value for '{name}'.")
            for widget in widgets[name]:
                appearance = widget["/AP"]["/N"]
                if not isinstance(appearance, StreamObject) or not appearance.get_data().strip():
                    raise PdfFormError(f"Could not create a visible appearance for '{name}'.")

        if draft:
            _mark_draft(writer, unresolved_required)
        payload = BytesIO()
        writer.write(payload)
    except PdfFormError:
        raise
    except _PDF_ERRORS as exc:
        raise PdfFormError("Could not fill this PDF. Its form structure or appearance may be malformed.") from exc

    try:
        with destination.open("xb") as output:
            output.write(payload.getbuffer())
    except FileExistsError as exc:
        raise PdfFormError(f"'{destination.name}' already exists. Choose a new output file to keep the original safe.") from exc
    except OSError as exc:
        raise PdfFormError(f"Could not save '{destination.name}'. Check that the folder exists and is writable.") from exc
    return destination
