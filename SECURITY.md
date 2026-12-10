# Security Policy

## Reporting a vulnerability

Please do not open a public issue for security problems. Report them privately through GitHub's [private vulnerability reporting](https://github.com/thirisnospoon/inhabitant/security/advisories/new). Include steps to reproduce and the version or commit you tested.

You should get a response within a few days. Fixes go to the `main` branch. Only the latest version is supported.

## Deployment notes

- The web interface has no built-in authentication. Bind it to loopback, as the default `compose.yaml` does, or serve it only behind an authenticating reverse proxy.
- Provide API keys and bot tokens through secret files (`*_FILE` variables), not through the image or the repository.
- Public web reading is off by default. When it is on, requests go only through the restricted HTTPS gateway in `app/network.py`.
