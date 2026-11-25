# Insecure Direct Object Reference (IDOR)

## What it is
IDOR is a broken access control flaw. The application uses an identifier from the request, such as /invoice?id=1042, and returns the object without checking that the current user is allowed to see it. Changing the ID exposes other users' data.

## How to prevent it
Check authorisation on the server for every object access: confirm the object belongs to the logged-in user or that their role permits it. Do not rely on hidden or hard-to-guess IDs alone.

## Testing for it
Log in as two different users and try to access each other's objects by changing IDs in URLs, request bodies and API calls.
