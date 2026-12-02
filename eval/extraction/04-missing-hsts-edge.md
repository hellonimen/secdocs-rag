# Missing HSTS header on the marketing site

Severity: Informational
Affected component: Marketing website (www)

## Summary
The marketing site does not send a Strict-Transport-Security header, so a user's first visit over plain HTTP can be downgraded by an attacker on the same network.

## Remediation
Send Strict-Transport-Security: max-age=31536000; includeSubDomains on all HTTPS responses.
