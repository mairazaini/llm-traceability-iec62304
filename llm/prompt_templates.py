"""llm/prompt_templates.py - pass 1 and pass 2 prompts."""

PASS1_PROMPT = """You are a software quality engineer reviewing IEC 62304 compliance.

Requirement (Risk Class {risk_class}):
"{requirement}"

Unit test summary:
"{test_summary}"

On a scale of 1 to 5, how likely is it that this test verifies the requirement, or a meaningful part of it?
1 = definitely not related
3 = possibly related
5 = clearly verifies the requirement or part of it

Respond with a single integer only. No explanation."""


PASS2_PROMPT = """You are an IEC 62304 traceability analyst for medical device software.

A traceability LINK exists whenever a unit test exercises behaviour described by a
requirement, INCLUDING when the test covers only PART of the requirement. Real
requirements are usually verified by several tests working together, so a single
test almost never covers a whole requirement on its own. Do not demand full
coverage. Judge only whether this test checks behaviour the requirement describes.

Safety Requirement:
ID: {req_id}
Risk Class: {risk_class}
Description: "{requirement}"

Unit Test:
Name: {test_name}
Summary: {test_summary}
Full source:
```python
{test_source}
```

Choose exactly one verdict:
- COMPLETE  : the test fully verifies the requirement
- PARTIAL   : the test verifies part of the requirement, or one of its conditions
- NOT_LINK  : the test is unrelated to the requirement
- REVIEW    : genuinely ambiguous; a human should decide

Respond in exactly this format:
VERDICT: [COMPLETE / PARTIAL / NOT_LINK / REVIEW]
CONFIDENCE: [0-100]
RATIONALE: [one or two sentences]
COVERAGE_TYPE: [complete / partial / none]"""
