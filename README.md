# Varuna

**A voice-first, multilingual sea-safety copilot for India's fishers, and a live command console for the people who protect them. Powered by Gemini.**

Built for DevFest Pune "Build with Gemini" (5 Dec 2026).

| App | What it is | Folder |
|---|---|---|
| **Varuna Fisher** | Mobile-first installable web app (PWA). Go / Caution / No-go verdict, voice questions in local languages, hold-to-send SOS, safe-return timer, boundary guard, advisories. | `varuna_fisher/` |
| **Varuna Command** | Web console for Coast Guard / Marine Police / Fisheries / Port. SOS inbox with AI triage, overdue boats, boundary items, advisory broadcast, shift brief. | `varuna_command/` |
| **Varuna API** | FastAPI on Cloud Run. Server-enforced roles, Gemini layer, live INCOIS / IMD data tools. | `varuna_backend/` |

## How Gemini is used

- **Speech in / language out**: the fisher speaks in their own language; Gemini transcribes it and answers in the same language.
- **Function calling over live data**: Gemini decides which tools to call (ocean state, safety verdict, maritime boundary, geocode, fishing zone). Every figure in the answer comes from a tool result; the model never invents numbers (`varuna_ai.py`, `llm_client.generate_with_tools`).
- **Multimodal SOS triage**: a photo and/or voice note become a structured incident (type, severity, people, hazard, translated transcript) on the Command console.
- **Translation**: authority advisories are translated into 8 coastal languages; UI strings for further languages are generated once and cached.
- **Long-context brief**: the last 6–24 h of events become a one-page handover brief.
- Also: catch-photo species candidates and permit/registration photo extraction (`/fisher/catch-check`, `/fisher/document-scan`).

**Safety rule:** the Go / Caution / No-go verdict is computed by deterministic thresholds over live data (`varuna_ai.compute_verdict`). Gemini explains, translates and triages; it never sets or overrides the verdict. Missing data shows **NO DATA**, never "safe". AI triage severity can raise but never lower what the fisher declared.

## Roles (server-enforced)

| Role | How obtained | Access |
|---|---|---|
| `fisher` | Sign in (default) | `/fisher/*`, `/public/*`, own data |
| `authority` | Invite code (`VARUNA_AUTHORITY_INVITE_CODES`) or verified email in `VARUNA_AUTHORITY_EMAILS` | everything above + `/command/*`, SAR, fleet, user admin |
| `admin` | `VARUNA_ADMIN_UIDS` / `VARUNA_ADMIN_EMAILS` | everything |

Roles are decided on the server from a verified Firebase ID token. The client cannot choose or write its role (Firestore rules deny all client access to roles/SOS/trips).

**Judges:** open Varuna Command, sign in with Google, enter invite code `<PUT DEMO CODE HERE>`.

## Live vs simulated (honesty note)

- **Live**: INCOIS ocean state / PFZ, IMD CAP alerts, tides, Gemini calls.
- **Simulated (always badged `SIMULATED`)**: the radar vessel-detection demo and the fleet-convergence simulator.
- Boundary geometry is simplified and approximate. "Not for navigation." Wording is always "requires verification", never "illegal".
- Overdue boats show their **departure point** unless the fisher opted into position sharing.

## Prior-work disclosure

Varuna reuses the data connectors and specialist agents from our earlier open-source marine project (ORCA, built for a different hackathon, since rebranded): `data_connectors/`, `agents/`, `orchestrator/`, `sar/`. Everything else (Gemini layer, auth/roles, persistence, SOS/trip/command APIs, both interfaces, deployment) was written for this event. See the git history.

## Run locally

```bash
cp varuna_backend/.env.example varuna_backend/.env   # add GEMINI_API_KEY, set VARUNA_ALLOW_DEV_AUTH=1 for local demo
docker compose up --build
# Fisher  http://localhost:3001   Command http://localhost:3002   API http://localhost:8000/docs
```
Local dev sign-in uses `Bearer dev:<name>` tokens (never enable `VARUNA_ALLOW_DEV_AUTH` in production). To become an authority locally, redeem your `VARUNA_AUTHORITY_INVITE_CODES` code in the Command gate.

Without Docker:
```bash
cd varuna_backend && pip install -r requirements.txt && uvicorn main:app --port 8000
cd varuna_fisher && python -m http.server 3001      # edit config.js for API_BASE
cd varuna_command && python -m http.server 3002
```
Tests: `cd varuna_backend && python -m pytest -q`

## Deploy to Cloud Run

```bash
export PROJECT_ID=... GEMINI_API_KEY=... FIREBASE_PROJECT_ID=... INVITE_CODE=...
export FIREBASE_WEB_API_KEY=... FIREBASE_AUTH_DOMAIN=... FIREBASE_APP_ID=...
./deploy/deploy.sh
```
Creates `varuna-api` (min-instances=1, Firestore store, CORS locked to the two UIs), `varuna-fisher`, `varuna-command`. Add both UI hostnames to Firebase Auth → Authorized domains, and restrict the Firebase web API key by HTTP referrer.

## Layout note

The Fisher app is designed around a living sea scene (`scene.js`): the tide staff shows the live wave height against the vessel class's real caution/unsafe limits, the pennant lengthens with gusts, and sky/sea palette follow the deterministic verdict. Mukta font files are bundled in `fonts/` so it works offline.

