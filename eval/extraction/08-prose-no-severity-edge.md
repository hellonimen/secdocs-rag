# Weak JWT secret in the mobile API

During testing we found that the mobile API signs its JSON Web Tokens with HS256 and the secret "changeme123", which appears in a public wordlist. With the secret, anyone can forge a token for any user, including administrators. The affected component is the mobile API token service. This is tracked as CWE-321 (use of a hard-coded cryptographic key). No severity was assigned in the original report.

## Remediation
Generate a long random signing secret, store it in a secrets manager, rotate it now, and invalidate all existing tokens.
