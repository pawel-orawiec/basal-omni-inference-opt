# Commit provenance

Every generated artifact records the commit it was made from (`git_commit`, and fields such as `build_git_commit`, `refit_git_commit` or `clone_head`). On 2026-12-01, before the repository was first published, the author and committer e-mail of the project's own commits was rewritten to a GitHub no-reply address. Nothing else changed: each rewritten commit has the same files (tree), dates, names and message as the original. But a commit's ID depends on its author, so the 111 commits made under the old address received new IDs. The first 20 commits were made under a different address; they and their IDs are unchanged, and the map lists them with identical old and new IDs.

Committed evidence was not edited, so it still records the original IDs. [`commit-map.tsv`](commit-map.tsv) maps each original ID to its new one, in history order:

```bash
grep ^0a22e73 docs/provenance/commit-map.tsv     # original ID (or a prefix) -> new ID
git show --stat <new ID>
```

`tests/test_commit_provenance.py` checks that every commit ID recorded in `artifacts/` is either in this map or in the history, and that every mapped commit exists.
