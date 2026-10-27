# Google Python Style Guide Summary

This document summarizes key rules and best practices from the Google Python Style Guide adapted for `fedex-mlops`.

## 1. Python Language Rules
- **Linting & Type Checking**: Run `ruff check` and `mypy` on modules to catch bugs and style issues early.
- **Exceptions**: Use specific built-in or domain exception classes. Never use bare `except:` clauses.
- **Global State**: Avoid mutable global state. Module-level constants use `ALL_CAPS_WITH_UNDERSCORES`.
- **Default Argument Values**: Never use mutable objects (`[]` or `{}`) as default argument values; use `None` and initialize inside the function.
- **Type Annotations**: Required on all new public functions, CLI handlers, KFP components, and Pydantic models.

## 2. Python Style Rules
- **Line Length**: Maximum 100 characters (enforced by `ruff`).
- **Indentation**: 4 spaces per indentation level.
- **Docstrings**: Use `"""triple double quotes"""` with summary, `Args:`, `Returns:`, and `Raises:` sections on public APIs.
- **Imports**: Group imports into standard library, third-party, and local `mdk`/`templates` imports.

## 3. Naming
- **General**: `snake_case` for modules, functions, methods, and variables (preserving upstream `mdk-lightweight` camelCase aliases such as `compilePipeline` / `loadComponentSpec` where needed for backward compatibility).
- **Classes**: `PascalCase`.
- **Constants**: `ALL_CAPS_WITH_UNDERSCORES`.
