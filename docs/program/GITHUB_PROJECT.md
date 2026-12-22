# GitHub Project tracking — Goal 1

Reuse GitHub **Project 6** (user board `/users/ConsciousEnergy/projects/6`) as the single roadmap SOT — do not create a parallel org project. <!-- pragma: allowlist secret -->

## Epic: Goal 1 — docs-first hub baseline

Landed on UMLENR `main` (PR #11). Remaining board work is upkeep, not a second hub rewrite.

| # | Issue | Done when |
|---|-------|-----------|
| 1 | Land `docs/program/` pack on UMLENR `main` | **Done** — PR #11 |
| 2 | Link hub README → program index | **Done** — root README → `docs/program/README.md` |
| 3 | Register child repos in `registries/repos.yml` | Matches org reality (refresh when child versions move) |
| 4 | Publish schema ownership rules | `schemas/README.md` merged |
| 5 | Adopt release manifest stub | Example reviewed; no fake “live” claims |
| 6 | Point Project board at LENR-Sim unlock checklist | Operators know next infra gate |
| 7 | DNS phase doc accepted | Apex stays WP.com phase 1 |
| 8 | Trust-planes doc accepted | CI ≠ deploy ≠ DAQ written policy |

## Parallel (not Goal 1 blockers)

| Track | Home | Note |
|-------|------|------|
| LENR-Sim public research preview | `lenr_sim_app` | Child pillar; live **0.4.4-beta** |
| Staging Swarm credentials | Operator laptop | Untracked tfvars / inventory |
| LENR-ARA (Coming soon) | Private | Path TBD; separate trust plane |
| LENR-ARA DAQ + `lenr-ara-daq-sample-v1` | Private | Later; see `LATER_GOALS.md` |
| Purple TUI evaluation | Operator laptop | Not a cutover gate; see `LATER_GOALS.md` |
| Connect LENR-ARA ↔ Sim | Post-stabilization | Research Mode / export contracts |
| Soft-archive legacy UMLENR | UMLENR | `archive/legacy-main`; PDF not pptx |
| Proteus refresh | After Goal 1 | Manifest alignment |
| Astro headless site | After DNS phase plan | Pages on `app.` / staging host first |

Full paste list: [`PROJECT_6_SEED.md`](PROJECT_6_SEED.md).

## Agent constraint

Cloud agents working only in `lenr_sim_app` may **prepare** this pack and
update pointers, but must not claim the UMLENR PR is opened unless the forge
returns a PR URL from an account with write access.
