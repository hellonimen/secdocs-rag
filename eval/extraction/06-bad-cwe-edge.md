# Open redirect after login

Severity: Low
CWE: CWE-XSS
Affected component: Login redirect parameter (?next=)

## Summary
The next parameter accepts any external URL, so a phishing link can send users to an attacker's site right after they log in to the real one.

## Remediation
Only allow relative paths or an allow-list of known domains in the next parameter.
