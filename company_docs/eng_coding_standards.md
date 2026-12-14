# Engineering Coding Standards

## Python Guidelines
All Python services target Python 3.12+, enforce PEP 8 formatting via `ruff`, require type annotations on public functions, and must maintain at least 85% unit test coverage in `pytest`.

## TypeScript Guidelines
Frontend and Node.js packages use TypeScript `strict: true` mode, ESLint, and Prettier. Avoid `any` types outside generated protobuf bindings.

## Code Review Rules
Every pull request requires at least one approving review from a code owner and passing CI checks before merging.
