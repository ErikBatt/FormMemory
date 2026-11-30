# FormMemory case study

## Start where employees already work

The product owner regularly completes paperwork in financial services. The information often already exists in business systems or PDFs, but locating several records and preparing them for an AI tool can take more effort than the individual answer warrants. That experience shaped FormMemory. Its broader idea is to accumulate persistent business context through ordinary work and to reuse it wherever it is relevant.

Form completion provided a familiar first interface. Employees bring records and a new form, choose a profile, and review the result. The prototype can connect a new field label to a previously saved fact without making the employee find the same document or write a prompt again. A confirmed reusable answer can improve the next form. The product owner designed the workflow, chose the requirements and safeguards, decided which results warranted changes, and personally accepted the demonstration. AI-assisted design conversations and coding agents supported implementation, testing, and critique.

## What the first approach missed

Early versions depended on software rules about field labels, roles, measurements, and the kinds of facts worth remembering. Those rules controlled several obvious mistakes, but the independent Form D evaluation exposed their cost. All 20 expected facts were in memory. Local retrieval withheld 15, and the five that reached the model surfaced only as suggestions. Removing the retrieval restriction let the model cite all 20 correctly in E1. Most still stayed out of the interface because later wording checks disagreed with the model.

A separate, read-only architectural audit traced the problem through retrieval, auto-fill, and memory. Exact-label requirements kept valid semantic matches out of the draft. Fixed memory categories kept durable new answers from being saved. Keyword rules also blocked some ordinary contacts and treated certain certificate fields like signatures. The project shifted interpretation and durability judgments to a single model request while keeping deterministic controls around what could be written to the form or retained.

## Give each layer the decisions it can make

The final profile workflow uses GPT-5.4 mini to extract candidates from records and GPT-6.2 Astra at medium reasoning to interpret blank fields. Local software validates extraction evidence, restricts matching to the selected profile, resolves cited IDs to current stored values, and enforces known conflicts, holds, and field protections. A clear match can fill the draft. Missing, stale, ambiguous, and conflicting information calls for review. People choose document destinations, check sources, correct values, and confirm what becomes reusable memory. Signing and submission remain human actions.

The first attempt at expanded filling produced four wrong automatic entries in live fictional tests. Dynamic memory and the local safeguards worked, but prompt changes alone did not make that matching configuration reliable enough for the demonstration. The owner kept a confirmation fallback and authorized a focused capability comparison. GPT-6.2 Sol avoided incorrect fills in its sample but missed a reworded worktable fact twice and sent more correct answers to confirmation. GPT-6.2 Astra recovered that fact on both attempts, preserved the known Form D answers, and detected the tested conflicts. The owner adopted Astra after checking the integrated app. The [evaluation report](../evaluation/README.md) separates those results from the replay and scale evidence.

## Build context through useful work

The prototype can already retain profile-specific facts across sessions, bring their evidence into review, and reuse human-confirmed information under new wording. That opens a path toward document management, contextual questions, and analysis over the same accumulated records. Automated filing, broader conversational access, and connections to email or CRM are future work. The design principle remains to start with an understandable task, preserve human judgment, and let useful context accumulate through work employees already do.
