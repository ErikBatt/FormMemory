# FormMemory
Building a persistent business memory layer for AI adoption

Upload what you already have. Complete what you need.

**[Read the three-page Product Brief](docs/PRODUCT_BRIEF.pdf)**  
**Demonstration video** · Owner recording pending. [Recording outline](docs/VIDEO_OUTLINE.md)

Small teams often have the information a form asks for somewhere in an old PDF. Finding it again takes work, and similar records can contain different answers. FormMemory keeps source-backed facts in local profiles so a new form can reuse what the business already knows.

![FormMemory workspace with a fictional property profile and separate areas for source documents and blank forms](docs/screenshots/01-workspace.jpg)

## The working prototype

Add existing text-bearing PDFs and confirm the profile to which each belongs. When you open a fillable PDF, FormMemory automatically enters answers that have clear support and asks about missing, uncertain, or conflicting information. Review the sources and answers before downloading an editable, unsigned PDF. Eligible answers you confirm can become reusable profile facts, and you can inspect, edit, or remove them.

The profile workflow uses **GPT-5.4 mini** for document ingestion and **GPT-6.2 Astra at medium reasoning** for semantic form matching. The application runs locally and keeps a SQLite knowledge store for each profile. Live processing sends relevant PDF content and matching facts to the OpenAI API.

This portfolio package is a **single-user local prototype for fictional data**. It supports text-bearing source PDFs and compatible fillable AcroForms. Scanned PDFs, arbitrary flat forms, and integrations with email or CRM are outside this prototype.

## Run locally

The instructions below use Windows PowerShell and Python 3.15.2. Run them from the repository root with that Python on your PATH.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
```

### Offline preview

The preview seeds two fictional equipment profiles and uses simulated extraction and matching. Start it from a PowerShell window.

```powershell
Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
$env:FORMMEMORY_PROFILE_WORKSPACE = (& .\.venv\Scripts\python.exe -B profile_preview_demo.py --seed).Trim()
& .\.venv\Scripts\python.exe -B -m streamlit run profile_preview_demo.py
```

Open [FormMemory](http://127.0.0.1:8501), select **Workshop Station A**, and upload `blank-equipment-check.pdf` from `data/profile-app/<printed workspace name>/`. Prepare the form, answer the operations-contact question, then preview and download the editable copy. Use **Ctrl+C** to stop the server.

Run the included offline checks with `& .\.venv\Scripts\python.exe -B -m unittest discover -v`. To run the normal app with your own authorized OpenAI project key and the supplied fictional property PDFs, follow the [demonstration walkthrough](docs/PROPERTY_DEMO.md).

## Supporting materials

- [Case study](docs/CASE_STUDY.md)
- [Evaluation report](evaluation/README.md)
- [Screenshots and capture context](docs/SCREENSHOTS.md)
