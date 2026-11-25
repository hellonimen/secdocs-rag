# Prompt Injection in LLM Applications

## What it is
Prompt injection is when text supplied by a user or found in retrieved content contains instructions that override the developer's instructions to a large language model. Indirect prompt injection hides those instructions inside documents, web pages or emails that the model later reads.

## Why it matters
If the model can call tools or see sensitive data, a successful injection can leak the system prompt, exfiltrate data or trigger unwanted actions.

## How to reduce the risk
Treat all model input and retrieved text as untrusted. Keep system instructions separate from data, give tools least privilege, require human approval for sensitive actions, and validate model output before it reaches a browser, database or shell.
