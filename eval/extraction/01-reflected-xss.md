# Advisory: Reflected XSS in the search page

Severity: High
CWE: CWE-79
Affected component: Customer portal search page (/search)

## Summary
The search page echoes the `q` parameter back into the HTML without escaping it. An attacker can send a victim a crafted link that runs JavaScript in their session and steals the session cookie.

## Remediation
Escape the query value for the HTML context before rendering it, and add a Content-Security-Policy that blocks inline scripts.
