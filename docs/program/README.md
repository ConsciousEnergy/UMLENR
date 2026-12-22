# UMLENR Goal 1 — docs-first program hub pack

**Status:** Goal 1 docs-first hub **landed** on UMLENR `main` (PR #11). This index is the living program pack.  
**Intent:** keep the public UMLENR repo the **encompassing program hub** (shared
docs, schemas, registries, release manifests). The LENR Simulation Application
is **one pillar** among Sim, LENR-ARA, DAQ, and later operator tooling — not the
whole program. Sim remains the **reference implementation** for Swarm / Ansible
/ Traefik / Terraform / Cloudflare runbooks.

Source pack: `lenr_sim_app` → `LENR_SIM_APP_v2/docs/program/UMLENR_GOAL1_HUB_PACK/`
(placeholders substituted). Soft-archive is already done
(`archive/legacy-main`, `archive/pre-hub-2026-12-01`). See
[`HUB_STAGING_RUNBOOK.md`](HUB_STAGING_RUNBOOK.md).

---

## Program goal (north star)

| Track | Near-term | Later |
|-------|-----------|-------|
| **UMLENR hub** | **In Development** — docs-first README + Goal 1 pack landed; [Project 6](https://github.com/users/ConsciousEnergy/projects/6) | Registries + manifests consumed by children | <!-- pragma: allowlist secret -->
| **LENR-Sim** (`lenr_sim_app`) | Public Swarm research preview **v0.4.4-beta** live (`/api/version`) | Deeper ARA coupling |
| **LENR-ARA** | **Coming soon** (private) | Lab assistant + claim gates; later Sim coupling |
| **DAQ** | **Coming soon** — separate trust plane | `lenr-ara-daq-sample-v1` sanitized samples |
| **Operator TUI** | Optional D-Force (`d4s`) | [Purple](https://github.com/erickochen/purple) (not a cutover gate) |
| **Project Proteus** | Refresh after hub baseline | Align release manifests |
| **Program site** | Apex stays WordPress.com (phase 1) | Headless Astro on Pages |
| **DNS** | Phased move to Cloudflare | Apex last; `api.` DNS-only |

---

## Historical staging (already done)

Soft-archive and the Goal 1 thin-hub PR are complete. Keep
[`HUB_STAGING_RUNBOOK.md`](HUB_STAGING_RUNBOOK.md) and
[`drafts/APPLY_TO_UMLENR.md`](drafts/APPLY_TO_UMLENR.md) as operator history —
do **not** retag, re-archive, or republish `drafts/UMLENR_README.md`.

Project board columns: `Backlog` → `Ready` → `In progress` → `Blocked` → `Done`

---

## Pack contents

| Path | Purpose |
|------|---------|
| [`PROGRAM_CHARTER.md`](PROGRAM_CHARTER.md) | Umbrella scope, child repos, non-goals |
| [`SCOPE_AND_MATURITY.md`](SCOPE_AND_MATURITY.md) | Three-repo matrix; In Development / Coming soon |
| [`LATER_GOALS.md`](LATER_GOALS.md) | Purple / ARA↔Sim / DAQ ladder (not cutover gates) |
| [`ENGINEERING_PRACTICES.md`](ENGINEERING_PRACTICES.md) | Program-wide practices; GPL-3.0 |
| [`HUB_STAGING_RUNBOOK.md`](HUB_STAGING_RUNBOOK.md) | Soft-archive + hub stage steps |
| [`PROJECT_6_SEED.md`](PROJECT_6_SEED.md) | Paste-ready Project 6 issues |
| [`INFRA_ALIGNMENT.md`](INFRA_ALIGNMENT.md) | Pointers to LENR-Sim Swarm/CF runbooks (no fork) |
| [`TRUST_PLANES.md`](TRUST_PLANES.md) | CI ≠ deploy ≠ DAQ security model |
| [`DNS_PHASES.md`](DNS_PHASES.md) | Cloudflare migration phases |
| [`registries/repos.yml`](registries/repos.yml) | Child-repo registry |
| [`schemas/README.md`](schemas/README.md) | Shared schema ownership rules |
| [`release/manifest.example.yml`](release/manifest.example.yml) | Release manifest stub |
| [`GITHUB_PROJECT.md`](GITHUB_PROJECT.md) | Goal 1 tracking checklist |
| *(omitted)* `drafts/UMLENR_README.md` | Root hub README already landed on `main`; draft not republished |
| [`drafts/APPLY_TO_UMLENR.md`](drafts/APPLY_TO_UMLENR.md) | Human apply + placeholder substitution |

---

## Relationship to LENR-Sim docs

Do **not** duplicate long runbooks here. Link:

- Current truth: `lenr_sim_app` → [`AGENTS.md`](https://github.com/ConsciousEnergy/lenr_sim_app/blob/dev/AGENTS.md)
- Topology SOT: `LENR_SIM_APP_v2/docs/v0.3.8-beta/THREE_NODE_SWARM_TOPOLOGY.md`
- Hands-on lab: `…/SWARM_OPERATOR_LAB.md`
- Unlock checklist: `…/FULL_STACK_BUILD_UNLOCK.md`
- Public cutover (done): `…/docs/v0.3.9-beta/SWARM_PUBLIC_CUTOVER.md`
- Runtime manifest: live `GET /api/version` (`lenr-runtime-manifest-v1`); docs under `…/docs/v0.4.3-beta/RUNTIME_MANIFEST.md`
