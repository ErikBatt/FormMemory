# Evaluation report

The published application comes from development checkpoint `8813e30`. All measured scenarios used fictional inputs. Automatic fills are counted before human edits. A source-backed suggestion still requires confirmation. The reports below describe distinct runs and populations.

## Controlled development and scale

| Evidence | Result |
| --- | --- |
| **Live extraction anchors** | The first three-document property run stopped at its audit after saving 15 of 18 expected facts. A focused live retest on the same three PDFs saved all 18, including three previously missed relationships. |
| **Live Forms A and B** | Across eight historical records and four completions, the successful workflow automatically entered 19 of 21 required values, all correctly. Human review resolved the other two. The confirmed rent and maintenance contact were reused after restart. The successful workflow used 12 requests and cost an estimated $0.02732. |
| **Simulated scale** | An offline browser rehearsal reached 101 profiles after creating one in the browser. An audit checked 104 archived PDFs and passed ten multiple-profile requirements. The exercise covered isolation, switching, assignment, duplicate detection, and corrections with simulated AI replies. It measured local workflow behavior. |
| **Live Form C, correction, and recorded replay** | The original run filled 9 of 18 memory-answerable values correctly but retained three one-time codes. A live correction blocked those writes and retrieved nine previously omitted sources. The then-current interface still withheld those nine, which a subsequent offline replay recovered as correct confirm-first suggestions. |

## Independent form and retrieval experiments

**Independent Form D, live.** An evaluator froze one unfamiliar template and used it across three fictional profiles. Of 20 answerable values, 15 were excluded by local retrieval. The other five were correct suggestions, with zero automatic fills. After human review, all 27 required values and 30 scored widget outcomes were correct, and the PDFs remained editable and unsigned. No temporary ticket was saved. Four durable new answers also went unsaved.

**E1, live and replay.** Broader retrieval sent all 20 relevant facts, and the mini model cited the right source for all 20. Local checks still exposed only five suggestions and zero automatic fills. Offline replay reproduced that outcome. The E2 replay of those replies exposed 20 correct suggestions while leaving automatic coverage unchanged.

**E2.1, live and replay.** The single-pass interpretation path produced 20 correct Form D suggestions and no automatic fills for that form. A response-handling bug originally hid some values on A, B, and C. After correction, replay of the ten earlier A–D replies yielded 30 correct automatic values and 29 correct suggestions across 59 answerable fields. In a separate live trap case, three suggestions were wrong and required human confirmation. Two of those replies had marked the wrong source as supported.

## Audit and final model selection

| Stage and evidence type | Result and decision |
| --- | --- |
| **Architectural Audit #037 · read-only review** | Traced the bottlenecks to exact-label auto-fill, narrow memory categories, broad protected-field patterns, and duplicated semantic rules. Recommended a single model decision path with objective local checks. |
| **Assignment #038 · 16 live requests and separate replay** | Dynamic memory saved and reused the worktable width while excluding a temporary code. The first live Form D pass filled all 20 known fields across three profiles. The expanded mini configuration also made four incorrect automatic fills across the live trap and unfamiliar cases. A confirmation fallback replay of all 16 replies yielded zero wrong automatic fills and five wrong suggestions. Form D's differently worded answers required confirmation again. Estimated live cost was $0.0473. |
| **Assignment #039 · controlled live capability comparison** | Sol at medium reasoning made 25 correct automatic fills and eight correct suggestions in ten requests, with zero incorrect fills or suggestions. It recognized 3/3 conflicts and missed the difficult memory paraphrase twice. Astra at medium reasoning made 31 correct automatic fills and zero incorrect fills or suggestions in ten requests. It recognized 4/4 conflicts and recovered the remembered `168 cm` twice. The same candidate prompt and schema were used. Historical mini replies furnished a separate replay comparison. Both candidate models used more reasoning than historical mini, so the experiment cannot isolate reasoning effort from model capability. Estimated total live cost was $0.4385. |
| **Assignment #040 · release-candidate live acceptance** | Five normal-app form matches and one intake request produced 16 correct automatic fills, zero incorrect fills and zero incorrect suggestions. The conflict was presented for review. The owner-facing workflow reused the durable new value and kept the pickup code out of memory. The browser automation file picker did not complete during that verification. Streamlit's test harness exercised uploads and verified the editable PDF bytes, while the browser replay showed source details and the preview. Estimated live cost was $0.151. |
| **Owner inspection and Assignment #041 · human review and offline verification** | The owner personally inspected the release candidate and accepted its functionality for the demonstration. The final freeze moved the privacy notice to the footer and adjusted header spacing, verified at 1280 × 900. The full development regression suite passed all **166 offline tests** at checkpoint `8813e30`. The development environment also passed `pip check`. |

## What the evidence supports

These are observations from a small set of fictional, sometimes repeated forms. They support the demonstrated workflow with the selected configuration. Difficult wording, unusual PDF layouts, outdated source information, and conflicting records can still require human judgment. The project did not measure employee time savings or demonstrate universal accuracy, production readiness, or regulatory compliance.

The [blank Form C](held_out/form_c_property_service_registration.pdf) and [blank Form D](held_out/form_d_rental_unit_record_update.pdf) are included for inspection. Expected answers, raw requests and replies, and recorded evaluation workspaces are kept in the private development archive.

## Publication package verification

A clean Python 3.15.2 virtual environment installed the listed requirements and passed `pip check`. The publication run passed all **19 bundled offline tests** from the three test modules included in this package. The full 166-test development suite is reported above. The documented equipment preview was also verified with its simulated extractor and matcher using Streamlit's test harness. It filled five values from the selected profile, asked one question, and produced a PDF with six editable fields after confirmation. The publication check made zero live API requests.
