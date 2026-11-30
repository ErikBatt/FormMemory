# FormMemory — Development Case Study

*From a recurring administrative problem to a working AI-powered application*

This case study accompanies the [FormMemory Product Brief](PRODUCT_BRIEF.pdf) and describes the development decisions, testing and lessons behind the working prototype.

## 1. Identifying the opportunity

In my work in financial services, I regularly encounter administrative tasks that require information our business already possesses. Completing a form can involve searching CRM records, locating previous documents, reconciling information and transferring individual facts into new paperwork.

Even when employees have access to a capable AI tool, much of this preliminary work remains. AI may be able to interpret a form and identify its answers, but employees must first assemble the relevant context. When a similar task arises, they often repeat that process.

I saw an opportunity to reduce not only manual data entry but also the work of preparing information for AI. Rather than asking employees to become better at prompting or organizing information specifically for AI, I wanted to build an application that would perform those functions as part of an existing administrative workflow.

FormMemory emerged from that idea. Its immediate purpose is to complete paperwork using persistent, reusable business information. Its broader purpose is to explore how ordinary administrative activity can gradually build the organizational context required for more advanced AI applications.

## 2. Designing around the employee

I deliberately began with a narrow, familiar task rather than attempting to build a comprehensive business automation platform. Form completion provides an understandable problem, a tangible output and an opportunity to evaluate whether persistent memory is genuinely useful.

The interface is organized around two actions: uploading documents the business already has and uploading forms it needs completed. Information is retained in separate profiles representing clients, properties, projects or other business entities. Employees do not need to write prompts, establish terminology mappings or maintain a knowledge base manually.

When a new editable PDF is uploaded, FormMemory retrieves information from the relevant profile, automatically populates clearly supported fields and asks the employee to resolve missing, uncertain or conflicting information. The employee can inspect sources, correct answers and export an editable PDF. Eligible newly confirmed information is retained for future use.

The distinction between preparing and approving a document is important. AI should reduce the work involved in producing a draft, while employees retain responsibility for reviewing it and making consequential decisions. FormMemory does not sign or submit documents.

I used fictional property-management records for the initial demonstration because they provide a realistic example of recurring paperwork across multiple independent entities. The underlying profile mechanism is generic rather than tied to property management. No employer or client records were used in development or testing.

## 3. Developing the prototype with AI

I approached development as a product owner with professional experience of the underlying problem. I defined the requirements, made decisions about the interface and architecture, evaluated the results and determined which improvements were worth pursuing.

I used ChatGPT for product specification, technical advice and development planning; OpenAI Codex for the principal software implementation and testing; and Claude Code for independent architectural review and additional engineering support. The application itself uses the OpenAI API.

This division of responsibilities enabled me to translate business requirements into working software through an iterative process. I established acceptance criteria, reviewed engineering reports, examined actual product behavior and preserved working versions before significant architectural changes. I also personally tested the application and its interface.

One of the most valuable aspects of the process was learning when to challenge an AI-generated technical recommendation. Producing working code was only part of the task. Determining whether the implementation actually served the employee and reflected the intended product required independent judgment.

## 4. Recognizing and correcting an architectural mistake

Early versions successfully extracted information, retained it across sessions and completed controlled sample forms. Performance deteriorated, however, when the application encountered an unfamiliar form.

In one evaluation involving three fictional rental-unit profiles, 20 required answers were already available in memory. The application surfaced only five as suggestions and automatically populated none. Employees would still have had to search for or manually enter information that FormMemory already possessed.

The subsequent investigation revealed that restrictive software rules were excluding 15 relevant facts before they reached the model. When those restrictions were relaxed, the model correctly identified all 20 answers, but additional software rules still prevented most of them from reaching the interface.

The initial response was to develop more elaborate semantic validation rules. I questioned this approach because it required conventional software to anticipate how businesses might express the same information. A system intended to serve unfamiliar industries could not reasonably depend on developers programming every possible variation of business terminology.

I commissioned an independent architectural audit of the application, extending beyond form completion to information extraction, retrieval, storage and memory updates. The audit identified a similar problem in persistent memory: genuinely reusable information was often rejected because its label did not fit a predetermined category or pattern.

I revised the development approach around a principle that emerged from this experience:

**Use intelligence to discover patterns. Use traditional software to optimize established patterns.**

Semantic interpretation and recognition of reusable information were increasingly delegated to the LLM. Conventional software remained responsible for persistent storage, profile isolation, validation of source references and stored values, permissions, application state and PDF operations.

This was not an argument for removing safeguards. It was an effort to distinguish objective constraints from software rules attempting to replicate linguistic and contextual reasoning.

## 5. Evaluating model capability rather than adding complexity

Removing unnecessary semantic restrictions improved the application's ability to act on its memory, but also exposed genuine limitations in the model configuration being used. In an expanded automatic-completion trial, the model produced four incorrect automatic fills. For example, it confused the floor area of an individual rental unit with the floor area of an entire building.

I preserved a conservative working version and evaluated more capable OpenAI model configurations before introducing additional verification layers or specialized rules.

GPT-6.2 Astra with medium reasoning produced 31 correct automatic fills, no incorrect automatic fills or suggestions, and correctly identified all four tested cross-label conflicts across ten live requests. It also retrieved a previously missed piece of stored information under unfamiliar wording on both attempts.

I selected this configuration for semantic form matching while retaining GPT-5.4 mini for document ingestion. In the model evaluation, Astra's median matching latency was approximately nine seconds, and its average estimated inference cost was approximately three cents per request. For an administrative task involving repeated document searches and manual entry, I considered the additional inference expense more promising than developing increasingly elaborate semantic rules. Actual business productivity and cost savings remain to be measured.

## 6. What the working prototype demonstrates

The final application was evaluated through the normal Streamlit workflow, in addition to earlier controlled trials and automated tests. Five live form-matching requests and one live document-ingestion request produced the following results:

- 16 correct automatic fills, with no incorrect automatic fills or suggestions observed.
- Appropriate handling of deliberately misleading fields and a conflicting-information scenario.
- Successful assignment of a newly uploaded document to the intended profile.
- Retention and subsequent reuse of a newly confirmed 168 cm worktable measurement after restarting the application, despite different wording on the later form. A one-time pickup code was not retained.
- Editable PDF export, source inspection, answer correction and incomplete-draft warnings.

The frozen development version passed 166 offline tests. Separate earlier simulated testing covered 101 profiles and verified the multiple-profile workflow and isolation under those test conditions.

The worktable example is particularly important to me: the application was able to learn a new category of information without that category having to be programmed in advance. This illustrates how the usefulness of an AI application can increase as employees perform ordinary work, without requiring a separate knowledge-management initiative.

These results are limited to fictional scenarios and supported PDF types. FormMemory has not been deployed at a client business, independently validated at production scale or evaluated in a timed employee productivity study. It still requires human review, and the small successful evaluations do not establish error-free performance on unfamiliar real-world documents. Production security, broader document support and integrations would require further development.

See the [evaluation report](../evaluation/README.md) for separate live, replay, automated and simulated results, including earlier failures.

## 7. Applying the lessons to small businesses

FormMemory reinforced my belief that successful AI adoption begins with understanding how a business actually operates. The appropriate solution may be a reusable ChatGPT prompt, a structured workflow using existing tools or a custom application. I would not recommend developing software merely because it is technically possible.

When working with a small business, I would begin by observing a recurring task alongside the people who perform it, identifying where their time is spent and testing the simplest AI-assisted approach. I would then evaluate the results with the employees, refine the process and help them understand how to use and verify it independently. More sophisticated automation would follow only where the demonstrated benefit justified it.

FormMemory is one example of this approach: a specific operational problem led to a working application, and testing helped determine where additional intelligence was useful and where conventional software or human judgment was more appropriate.

My objective is to help businesses realize tangible benefits from AI without requiring them to reorganize their operations around it. The most useful implementation is one that employees can understand, trust and incorporate into their ordinary work.
