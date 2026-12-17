# Agent guidance

## Repository-local skills and refactoring

- Before editing code, load `implement-code-change`, including when discussion or review turns into implementation. The delivery owner commits each verified unit, checks RoboRev and opens a draft PR or updates the existing PR after the first commit when a remote exists. Respect explicit task limits and publication permissions.
- When the same skill name is available from multiple locations, always use the repository-local skill under `$REPO_ROOT/.agents/skills/`. Repository-local skills take precedence over user-global skills. Do not load or apply the corresponding skill from `$HOME/.agents/skills/` when a repository-local version exists.
- Consider the repository's current publication state and backwards-compatibility requirements recorded in `.agents/refactor-policy.md` in all interactions.
