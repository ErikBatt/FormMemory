# Reproduce the fictional demonstration

Use the [offline equipment preview](../README.md#offline-preview) to inspect the interface without a project key. Follow the steps below to exercise the final matching configuration with your own authorized OpenAI project. Processing a historical PDF or preparing a blank form incurs a billable request. Results can vary.

## Start with empty profiles

From the repository root after installing the dependencies, run the following in PowerShell. Save the printed workspace name if you want to reopen it later.

```powershell
$env:FORMMEMORY_PROFILE_WORKSPACE = (& .\.venv\Scripts\python.exe -B .\scripts\setup_property_workspace.py).Trim()
$env:FORMMEMORY_PROFILE_WORKSPACE
$keyInput = Read-Host 'Enter your OpenAI project API key privately' -AsSecureString
try {
    $env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', $keyInput).Password
    & .\.venv\Scripts\python.exe -B -m streamlit run app.py
} finally {
    Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
    $keyInput.Dispose()
    Remove-Variable keyInput
}
```

Open [FormMemory](http://127.0.0.1:8501). To reopen saved work after a restart, set the same workspace name and repeat the masked-key launch block without running the workspace setup again.

## Assign, complete, and reuse

1. Select **Willow Court — Unit 204**. In **Existing documents**, upload `06_unit_204_property_information.pdf` and `07_unit_204_inspection_record.pdf` from [property historical PDFs](../samples/property_demo/historical/). Click **Process documents**, check both destinations, and choose **Confirm resolved assignments**.
2. Prepare [Form D](../evaluation/held_out/form_d_rental_unit_record_update.pdf) under **Forms to complete**. The form uses different wording for existing facts such as floor area and rent. Check an automatic entry under **Review answers → See sources or correct an answer**. Answer genuinely missing questions or leave them open to see the draft warning.
3. For a conflict example, assign historical files `01`, `02`, and `03` to **Maple Apartments — Unit 101**. Prepare [Form A](../samples/property_demo/forms/form_a_property_verification.pdf) and inspect the rent alternatives. Choose the value supported by the current record. Ask the operator to leave any date or scope uncertainty for review.
4. Under **Manage profiles**, create **East Finch Map Archive — Annex 2**. Prepare [the learning form](../samples/memory_demo/memory-first.pdf). Confirm `168 cm` for the worktable width and enter a fictional pickup code such as `COURIER-DEMO-17`. Check **Manage saved information** for the saved width. Prepare [the differently worded reuse form](../samples/memory_demo/memory-reuse-rephrased.pdf) in the same profile and review the width and the blank new pickup-code field.
5. Choose **Prepare draft PDF**, inspect the preview, and use **Download PDF**. Open the download in a PDF viewer and verify that fields remain editable. Signing and submission are separate human actions.

For a short recording, prestage both property sources and use the fictional `openworks-rc-unit-102-intake.pdf` from the same historical PDFs folder to show assignment review for Maple Apartments — Unit 102. The [video outline](VIDEO_OUTLINE.md) lists the compact sequence.

