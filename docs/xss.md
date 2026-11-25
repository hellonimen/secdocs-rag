# Cross-Site Scripting (XSS)

## What it is
XSS happens when an application includes untrusted input in a web page without escaping it, so the browser runs attacker-controlled JavaScript. This can steal session cookies or perform actions as the victim.

## How to prevent it
Escape output by context (HTML, attribute, JavaScript, URL). Modern template engines escape HTML by default; do not disable it. Avoid inserting untrusted data with innerHTML.

## Extra protection
A Content-Security-Policy header limits where scripts can load from, which reduces the impact of an XSS bug. Mark session cookies HttpOnly so JavaScript cannot read them.
