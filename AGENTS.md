# Project development rules

These rules apply to every future coding request for this project.

- Work in `D:/CSC 475 project` on `main` only. Never create feature branches or worktrees. If the active branch is different, return to `main` while preserving existing work.
- Implement or modify exactly one production function per user request, following the agreed feature order. Do not bundle additional helper functions or later feature functions into the same request.
- Include only tests, dependencies, package setup, and configuration needed to support that one function. Test methods and fixtures are not additional production functions.
- Verify the function and run the project's tests before committing. Summarize what changed and the verification result.
- After each coding request, commit the verified change on `main`. Stage only files belonging to the request and preserve unrelated work. Do not push unless explicitly requested.
- The entire commit message must be a single line of at most 50 characters, counting all spaces, type, scope, and punctuation. Do not add a body.
- Use Conventional Commits: `type(scope): description` or `type: description`. Begin the English description with an imperative verb such as `add`, `fix`, `remove`, or `update`; omit the final period.
- Keep each commit to one logical change. Common types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `build`.
- Reference: `C:/Users/Chosubin/Downloads/git_commit_message_rules.md`. The user's strict 50-character limit overrides that document's approximate recommendation.
- Do not create a README or change the original draft at `D:/CSC 475/ECE-475-Project`.
- Current development scope is genre classification through the November 8 PI1-PI3 milestone. Do not implement timing/scaling, augmentation, composer classification, or composition unless the user changes the scope.
- When announcing the current or next coding step, always name both the file and function, for example `genre/features.py::features_from_signal()`.
