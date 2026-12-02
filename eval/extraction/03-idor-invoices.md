# IDOR exposes other customers' invoices

Risk rating: Moderate
CWE-639
Affected: Billing service invoice download endpoint (/invoices/{id})

## Summary
Invoice IDs are sequential and the endpoint does not check that the invoice belongs to the logged-in user. Changing the ID in the URL downloads another customer's invoice, including their name and address.

## Recommendation
Check ownership on the server for every invoice request and return 404 when the invoice belongs to someone else.
