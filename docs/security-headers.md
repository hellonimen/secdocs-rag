# HTTP Security Headers

## Strict-Transport-Security
HSTS tells browsers to only use HTTPS for the site, blocking SSL-stripping attacks. A common value is max-age=31536000; includeSubDomains.

## Content-Security-Policy
CSP restricts where scripts, styles and other resources can be loaded from. It is one of the strongest defences against XSS.

## X-Frame-Options and X-Content-Type-Options
X-Frame-Options: DENY stops other sites from framing the page, preventing clickjacking. X-Content-Type-Options: nosniff stops browsers from guessing file types and executing them as scripts.
