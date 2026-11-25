# SQL Injection

## What it is
SQL injection happens when user input is placed directly into a database query string. An attacker can then change the meaning of the query, for example turning a login check into one that always returns true.

## How to prevent it
Use parameterised queries (prepared statements) so user input is always treated as data, never as SQL code. ORMs do this by default when used correctly. Avoid building queries with string concatenation or f-strings.

## Defence in depth
Give the application's database account the least privilege it needs, so a successful injection cannot drop tables. Validate input types and lengths, and log database errors without showing them to users.
