# Agent guidance

## Repository-local skills and refactoring

- When the same skill name is available from multiple locations, always use the repository-local skill under `$REPO_ROOT/.agents/skills/`. Repository-local skills take precedence over user-global skills. Do not load or apply the corresponding skill from `$HOME/.agents/skills/` when a repository-local version exists.
- Consider the repository's current publication state and backwards-compatibility requirements recorded in `.agents/refactor-policy.md` in all interactions.

## Python documentation and examples

Use the repository-local [python-documentation skill](.agents/skills/python-documentation/SKILL.md) when writing or reviewing documentation, including docstrings and gallery examples outside `docs/`.
