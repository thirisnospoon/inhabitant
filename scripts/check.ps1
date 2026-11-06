$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    & python -m ruff check app tests
    if ($LASTEXITCODE -ne 0) { throw 'Lint failed' }
    & python -m ruff format --check app tests
    if ($LASTEXITCODE -ne 0) { throw 'Format check failed' }
    & python -m mypy
    if ($LASTEXITCODE -ne 0) { throw 'Type check failed' }
    & python -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
    & node --check frontend/app.js
    if ($LASTEXITCODE -ne 0) { throw 'Frontend syntax check failed' }
} finally {
    Pop-Location
}
