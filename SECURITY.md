# Security

Please report a vulnerability privately, with **Report a vulnerability** in the Security tab of this
repository, and not in a public issue.

## What the service protects

- Every API call needs a key with a role, except `/api/health`, `/api/ready`, `/api/meta`, `/api/docs` and
  `/metrics`. Keep `/metrics` inside your network: it shows activity, not content.
- Nobody can approve a plan from a run they started. Give each person one name and one key.
- Keys are compared by their SHA-256 digest, and the configuration may hold the digest only.
- Policy conditions are parsed into a whitelist of comparisons. They cannot run code.
- Requests are limited in size, and per key in frequency.

## What you must add

- HTTPS, with a reverse proxy in front of the service. It speaks plain HTTP.
- Your own keys in `ADIE_API_KEYS`. Without them the keys are public.
- Backups: `adie backup FILE` copies the database while the server runs.

CI checks dependencies and the image for known vulnerabilities, and analyses the code with CodeQL.
Nobody has done a penetration test.
