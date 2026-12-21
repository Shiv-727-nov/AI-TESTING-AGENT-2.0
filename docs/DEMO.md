# M1 + M2 demo walkthrough

A 5-minute script for showing what is built: the app and database (M1), and
the ingestion pipeline that turns any supported input into traceable source
segments (M2).

**No LLM is involved anywhere in this demo.** That is the point: the source is
not handed to a model. M2 first converts different input formats into one
normalized `SourceSegment` representation with stable IDs, so that later AI
processing can trace every conclusion back to the exact source text.

## Vocabulary

| Table | Means |
|---|---|
| `websites` | The application or site under test |
| `projects` | **A testing scope within that application** — not a whole application |
| `documents` | Source inputs belonging to that testing scope |
| `source_segments` | Normalized, individually addressable pieces of those documents |

One application commonly has several testing scopes:

```
Demo E-Commerce Application
├── Authentication Screens      (login, registration)
└── Checkout and Payment        (cart, payment)
```

## Before the demo

```bash
.\.venv\Scripts\Activate.ps1      # Windows
alembic upgrade head              # should already be at 0001 (head)
uvicorn app.main:app --reload --port 8001
```

Open **http://127.0.0.1:8001/docs**. The `demo` tag holds the whole flow.

## Step 0 — M1: the app and the database are real

- `GET /health` → `200 {"status":"ok", ...}`
- `GET /demo/status` → PostgreSQL connection facts, the applied Alembic
  revision (`0001`), the list of tables, and row counts.

The status response deliberately contains **no password and no API key**.

## Step 1 — the application context

`POST /demo/websites`

```json
{"name": "Demo E-Commerce Application", "base_url": "https://demo-shop.example.com"}
```

Keep the returned `id`.

## Step 2 — the testing scope

`POST /demo/projects`

```json
{"website_id": "<website id>", "name": "Authentication Screens",
 "description": "Login and registration flows"}
```

Keep the returned `id`. Say out loud: *this is a testing scope, not a separate
application — the same site will also have a "Checkout and Payment" project.*

## Step 3 — ingest a document

Either paste text (Swagger pre-fills the sample):

`POST /demo/ingest/text` with `project_id` and the sample `login.txt` text.

Or upload the file: `POST /demo/ingest/file` with `docs/demo/login.txt`
(`GET /demo/sample-document` serves the same content).

The response shows the pipeline that actually ran:

```
input: login.txt
adapter: txt
normalization: decode, Unicode NFC, whitespace, paragraphs
segmentation: N segments (1-3 sentences each)
canonical ids: seg_xxxxxx_0000 .. seg_xxxxxx_000N
persisted: documents + source_segments (PostgreSQL)
```

…followed by the segments themselves, each with `segment_id`, `text`,
`ordinal`, `page`, and any metadata the format offered.

**What you should see** for `login.txt` — **3 segments**, not one per line:

| ordinal | segment_id | text |
|---|---|---|
| 0 | `seg_<doc>_0000` | Login Screen |
| 1 | `seg_<doc>_0001` | The user enters their email and password. The user clicks the Login button. The system validates the credentials. |
| 2 | `seg_<doc>_0002` | If the credentials are valid, the user is redirected to Dashboard. If the credentials are invalid, an error message is displayed. |

Segments hold 1–3 sentences (50–300 characters), so short consecutive
sentences are grouped rather than emitted one per line. The heading stays on
its own because a blank line ends that block. Sentences are never cut in half,
and a segment never spans two pages or two speakers.

Try a second format to make the convergence obvious — upload a PDF and show
that its segments carry `page` numbers, or paste a transcript and show
`start_time` / `end_time`. Different inputs, one representation.

## Step 4 — what was persisted

- `GET /demo/projects/{project_id}` → document and segment counts
- `GET /demo/projects/{project_id}/documents` → the document plus adapter
  metadata (page count, encoding, speakers)
- `GET /demo/projects/{project_id}/segments` → segments **grouped under the
  document they came from** — the traceability chain, end to end

## Step 5 — show it in PostgreSQL

In pgAdmin or `psql -U postgres -d ai_testing_agent`:

```sql
SELECT w.name AS website,
       p.name AS testing_scope,
       d.filename,
       s.segment_id,
       s.ordinal,
       left(s.text, 60) AS text
FROM source_segments s
JOIN documents d ON d.id = s.document_id
JOIN projects  p ON p.id = d.project_id
JOIN websites  w ON w.id = p.website_id
ORDER BY d.created_at, s.ordinal;
```

That single query walks the whole chain:
`websites → projects → documents → source_segments`.

## The closing point

```
login.txt  →  document_id  →  seg_7f3a91_0001  →  "The user enters their email
and password. The user clicks the Login button. The system validates the
credentials."
```

The ID is canonical (`seg_<doc-short-id>_<ordinal>`), globally unique, and
permanently tied to its document. When M3 asks a model to reconstruct the
application flow, every claim it makes will cite these IDs — so a reviewer can
always jump from an AI conclusion back to the sentence it came from.

## Notes

- The demo endpoints add no business logic; they call the same
  `IngestionService` the tests exercise.
- Disable them in a non-demo environment with `DEMO_API_ENABLED=false`.
