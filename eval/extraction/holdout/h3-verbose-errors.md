# Stack traces shown to users

Our scan of the checkout service showed full Java stack traces, including library versions and internal hostnames, whenever a payment request was malformed. We rated this as low risk because no secrets were included. It maps to CWE-209 (information exposure through an error message).

## Remediation
Return a generic error page to users and log the full details only on the server.
