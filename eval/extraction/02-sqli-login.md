# SQL injection in the login form

**Severity:** Critical
**Weakness:** CWE-89 (SQL Injection)
**Component:** Authentication API, POST /api/login

## Description
The username field is concatenated directly into a SQL query. Entering `' OR '1'='1' --` as the username logs in as the first user in the table, which is the administrator.

## Fix
Use parameterised queries for every database call and give the application's database account only the permissions it needs.
