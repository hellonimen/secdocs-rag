# Server-side request forgery in webhook tester

| Field | Value |
|---|---|
| Severity | High |
| CWE | CWE-918 |
| Affected component | Integrations webhook test button |

## Impact
The "test webhook" feature fetches any URL the user enters, including http://169.254.169.254/, which exposes cloud credentials from the metadata service.

## How to fix
Resolve the hostname and block private, loopback and link-local addresses before making the request.
