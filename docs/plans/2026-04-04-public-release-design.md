# Public Release Design

**Project:** `hierarchical-rag-retrieval`

**Date:** 2026-04-04

## Goal

Turn the thesis repository into a public-facing project that other users can actually install and use. The primary public surface is a Python library that lets users apply the retrieval algorithm to their own text corpus after `pip install`. A secondary surface is the Web demo, which should remain available for showcasing and manual verification.

## Non-Goals

- Do not redesign or replace the thesis core retrieval algorithm.
- Do not continue supporting the experimental multi-level index path.
- Do not add new retrieval features that are unrelated to release-readiness.

## Product Scope

### Primary user path

An external user should be able to:

1. `pip install hierarchical-rag-retrieval`
2. Import the documented public API from a stable package namespace
3. Provide their own `list[str]` texts
4. Generate embeddings
5. Build a retrieval tree
6. Query the tree and receive retrieval results

### Secondary user path

A contributor or evaluator should be able to:

1. Clone the repository
2. Install development dependencies
3. Start the FastAPI demo
4. Use the demo against prepared data without relying on repo-only import hacks

## Architecture Direction

The project should be reorganized around one formal Python package namespace, `hierarchical_rag`, which exposes the supported retrieval API. The Web app should consume that same package exactly as an external user would, instead of importing via `src...`, mutating `sys.path`, or depending on application-only configuration from algorithm modules.

The current experimental multi-level retrieval modules should be removed from the product path and from the public API. Git history preserves the research trail, so release quality should prioritize a smaller, coherent supported surface over retaining unused experimental modules.

## Core Algorithm Protection

The following logic is intentionally preserved as the thesis core:

- Hierarchical clustering tree creation
- Tree traversal and retrieval
- Query chunking and extraction-based retrieval flow
- Embedding workflow needed to power retrieval

Refactoring should focus on package boundaries, configuration flow, API naming, tests, docs, and release ergonomics. If an algorithm file must change, the change should be limited to dependency cleanup, import cleanup, configuration injection, or other release-readiness work.

## Mandatory Structural Fixes

### Packaging

- Stop publishing sibling packages (`retrieval`, `utils`, `data_processing`) as the de facto API.
- Move or re-export supported functionality under `hierarchical_rag`.
- Ensure the built wheel can be imported in a clean environment.
- Align `pyproject.toml`, `setup.py`, and package layout.

### Imports

- Remove `sys.path.append(...)` usage from library code.
- Remove library dependencies on `app.config`.
- Replace `src...` imports with package-relative or package-root imports.

### Configuration

- Library defaults should live in the package, not in the demo app.
- App-specific settings should remain in `app/`.
- Supported algorithm parameters should be explicit function args or package constants.

### Demo

- The FastAPI demo must import from the formal package.
- Demo startup should degrade clearly when optional dependencies or API keys are missing.
- The UI should stop advertising removed multi-level capabilities.

### Documentation

- README should present the supported `pip install` path first.
- Usage examples must use the real public package namespace.
- Demo setup should be clearly separated from library usage.
- Publishing docs should validate installability and importability correctly.

### Testing

The project needs automated verification for:

- Public package import
- Minimal end-to-end user corpus workflow
- Optional extraction flow boundaries
- Demo app startup or route-level smoke coverage

## Release Standard

The release is successful when all of the following are true:

1. A clean environment can install the package.
2. The documented public imports work without repository-specific paths.
3. A user can run the README quickstart on their own texts.
4. The demo app imports the package rather than internal repo-only paths.
5. Removed multi-level modules are absent from docs and public API.
6. Tests verify the supported public paths.

## Risks

- Packaging refactors can accidentally break algorithm imports if done in one large sweep.
- Documentation can drift again unless tests assert the supported public surface.
- Demo code may still hide package coupling unless it is validated after the package refactor.

## Recommended Migration Strategy

1. Define the final supported package namespace.
2. Add tests for the intended public workflow.
3. Refactor imports and package structure until tests pass.
4. Remove multi-level modules from code and docs.
5. Update the demo to use the public package.
6. Rewrite release docs around the final verified workflow.
