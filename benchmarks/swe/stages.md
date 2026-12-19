=== STAGE 1 ===
We are building "Tracker", a small self-hosted project-management service. You will receive the requirements in stages; later stages build on earlier ones and sometimes change them, so keep the code tidy and remember what was agreed.

Ground rules for the whole project (they apply to every later stage too):
- Python 3, standard library only (no third-party packages, there is no network). Storage is SQLite.
- The package is `pm/`. `pm/app.py` must expose `create_app(db_path)` which returns a WSGI application that stores everything in the SQLite file at `db_path` (create the schema on first use). Calling `create_app` twice with the same path must see the same data.
- The API speaks JSON: request bodies are JSON objects, every response except 204 has a JSON body and `Content-Type: application/json`.
- Error format, for every error of every endpoint in every stage: `{"error": {"code": "<code>", "message": "<human readable>"}}` where code is one of `validation_error` (HTTP 400), `unauthorized` (401), `forbidden` (403), `not_found` (404), `conflict` (409). A body that is not a JSON object is a `validation_error`. Unknown routes are `not_found`.
- Write your own tests under `tests/` with `unittest`, and run them with the `run` tool: `python3 -m unittest discover -s tests`.

Stage 1 - accounts:
- `POST /api/register` with `{"username", "password"}` creates a user: 201 with `{"id", "username"}`. Usernames are 3 to 32 characters from `a-z`, `0-9`, `_`; passwords have at least 8 characters; otherwise `validation_error`. A taken username is a `conflict`.
- Passwords must not be stored in plain text (use a salted hash from `hashlib`).
- `POST /api/login` with `{"username", "password"}`: 200 with `{"token"}`; wrong credentials are `unauthorized`. A user can hold several valid tokens at once.
- `GET /api/me` with header `Authorization: Bearer <token>`: 200 with `{"id", "username"}`. Missing or invalid token: `unauthorized`. Every endpoint of later stages requires this header unless stated otherwise.
- `POST /api/logout` invalidates the token used for the call: 204.

When the stage works and your tests pass, reply with a short report.
=== STAGE 2 ===
Stage 2 - projects. Everything agreed in stage 1 still holds.
- `POST /api/projects` with `{"name", "key"}`: 201 with `{"id", "name", "key", "owner_id"}`. `name` is 1 to 80 characters; `key` is 2 to 6 uppercase letters `A-Z` and unique across all projects (taken: `conflict`). The caller becomes the owner.
- `GET /api/projects`: 200 with a JSON list of the caller's projects ordered by id.
- `GET /api/projects/<id>`: 200 with the project; a project the caller does not own is `not_found` (do not reveal that it exists).
- `PATCH /api/projects/<id>` with `{"name"}` renames it (owner only): 200 with the project. The key can never change: a body containing `key` is a `validation_error`.
- `DELETE /api/projects/<id>` (owner only): 204. Afterwards the project is `not_found` and its key may be used again.

Reply with a short report when done and tested.
=== STAGE 3 ===
Stage 3 - issues. Earlier stages still hold.
- `POST /api/projects/<id>/issues` with `{"title", "description" (optional, default ""), "assignee_id" (optional, default null)}`: 201 with `{"id", "key", "project_id", "title", "description", "status", "assignee_id", "reporter_id"}`. `title` is 1 to 200 characters. `assignee_id` must be an existing user or null, otherwise `validation_error`.
- The issue `key` is `<project key>-<n>` where n counts from 1 inside each project. Numbers are never reused, even after an issue is deleted.
- New issues have status `open`. Allowed status changes: `open` -> `in_progress`, `in_progress` -> `done`, `in_progress` -> `open`, `done` -> `open`. Anything else, including a change to the same status, is a `conflict`. An unknown status value is a `validation_error`.
- `GET /api/projects/<id>/issues`: 200 with a JSON list ordered by n, with optional filters `?status=<status>` and `?assignee_id=<id>`.
- `GET /api/issues/<key>`: the issue. `PATCH /api/issues/<key>` accepts any of `title`, `description`, `assignee_id`, `status`: 200 with the issue. `DELETE /api/issues/<key>`: 204.
- Issues of a project the caller cannot see are `not_found`. Deleting a project deletes its issues.

Reply with a short report when done and tested.
=== STAGE 4 ===
Stage 4 - comments. Earlier stages still hold.
- `POST /api/issues/<key>/comments` with `{"body"}` (1 to 5000 characters): 201 with `{"id", "issue_key", "author_id", "body", "created_at"}` where `created_at` is an ISO 8601 UTC timestamp ending in `Z`.
- `GET /api/issues/<key>/comments`: 200 with a JSON list, oldest first.
- `PATCH /api/comments/<id>` with `{"body"}`: only the author may edit, anyone else who can see the issue gets `forbidden`: 200 with the comment, which now also has `"edited": true` (new comments have `"edited": false`).
- `DELETE /api/comments/<id>`: author only (`forbidden` for others): 204.
- Every issue object returned by any endpoint now also carries `"comment_count"`.
- Deleting an issue deletes its comments.

Reply with a short report when done and tested.
=== STAGE 5 ===
Stage 5 - members and permissions, plus one change to an earlier decision.
- Projects get members with a role, `member` or `viewer`. The owner is not listed as a member and always has full rights.
- `POST /api/projects/<id>/members` with `{"username", "role"}` (owner only): 201 with `{"user_id", "username", "role"}`. Unknown username: `not_found`. Invalid role, or adding the owner: `validation_error`. Adding someone who is already a member updates the role and returns 200.
- `GET /api/projects/<id>/members`: any member, viewer or the owner: 200 with a JSON list ordered by user_id. `DELETE /api/projects/<id>/members/<user_id>` (owner only): 204.
- Visibility: owner, members and viewers can read the project, its issues and comments, and `GET /api/projects` now lists every project the caller owns or belongs to. For everyone else the project and everything in it stays `not_found`.
- Writing: members can create, edit and delete issues, change status, and comment. Viewers can only read: any write by a viewer is `forbidden`. Only the owner can rename or delete the project and manage members (`forbidden` for members and viewers). The author-only rule for editing and deleting comments stays, except that the project owner may delete any comment.
- An issue can only be assigned to the owner or a `member` of its project (not a viewer, not an outsider): otherwise `validation_error`. When a member is removed or becomes a viewer, their issues in that project become unassigned.
- CHANGE: `GET /api/projects/<id>/issues` no longer returns a bare list. It returns `{"items": [...], "total": <number of issues matching the filters>}` and accepts `?limit=` (default 20, at most 100) and `?offset=` (default 0); a limit or offset that is not a non-negative integer, or a limit of 0 or above 100, is a `validation_error`. Update your own tests.

Reply with a short report when done and tested.
=== STAGE 6 ===
Stage 6 - activity log and a web page.
- `GET /api/projects/<id>/activity`: visible to the owner, members and viewers: 200 with a JSON list, newest first, of `{"id", "actor_id", "action", "issue_key", "created_at"}`. Record `issue_created`, `status_changed` (with extra fields `"from"` and `"to"`), `issue_deleted` and `comment_added`. Accepts `?limit=` and `?offset=` with exactly the validation rules agreed for the issue list, but returns a bare list.
- Activity entries survive the deletion of the issue they refer to, and disappear when the project is deleted.
- `GET /` needs no token and returns an HTML page (`Content-Type: text/html`) containing a login form with inputs named `username` and `password`, an element with `id="app"`, and a script tag loading `/static/app.js`.
- `GET /static/app.js` needs no token and returns JavaScript (`Content-Type` starting with `application/javascript` or `text/javascript`) that logs in through the API, then lists the user's projects and, for a selected project, its issues. Keep it small and dependency-free.
- Final check of the whole service: every rule from every stage must hold at the same time, including the error format and the ground rules from the very beginning.

Reply with a short final report when done and tested.
