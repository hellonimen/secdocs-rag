# Indirect prompt injection in the support chatbot

CVSS v3.1 base score: 9.1
Weakness: CWE 1427
Affected component: Support chatbot document retrieval (RAG pipeline)

## Summary
The chatbot retrieves help-centre articles that customers can edit. A hidden instruction in an article made the chatbot reveal other users' ticket details when asked an ordinary question.

## Mitigation
Treat retrieved documents as untrusted data, filter instruction-like text before it reaches the model, and remove the chatbot's access to other users' tickets.
