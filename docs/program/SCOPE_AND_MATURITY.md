# Scope and maturity (three-repo matrix)

**Audience:** humans and agents staging the public UMLENR hub.  
**Framing:** UMLENR is the **encompassing program hub**. The LENR Simulation
Application is **one pillar**, not the whole program.

Status language for the public hub:

- Program / hub: **In Development**
- Private or unreleased children: **Coming soon** (no private clone URLs on the
  public README)

## Matrix

| Surface | Visibility (forge) | Maturity | Hub treatment |
|---------|-------------------|----------|---------------|
| `UMLENR` | Public | **Docs-first program hub** on `main` (**In Development**). Historical trees (Py Sims, `LENR_ARA_GPT`, `LENR_Math_Sim`, datasets) live on soft-archive branch `archive/legacy-main` (tag `archive/pre-hub-2026-12-01`). | Program narrative, schemas, registries |
| `lenr_sim_app` | Public | Most developed child — live Swarm share **0.4.4-beta** (`/api/version`); `lenr-sim-beta` / `app.` / `api.` | One pillar; link product README for deep onboarding |
| `LENR_ARA` (private product) | Private | Private lab-assistant trains (DAQ, vision, claim gates) | **Coming soon** — agentic lab assistant; no private clone URL |
| LENR-ARA DAQ software | Private | Planned | **Coming soon** — separate trust plane |
| Public ARA lineage (context) | Public | Historical (`ARA`, `gpt-ARA`, archived `LENR-Project`, UMLENR `LENR_ARA_GPT/` on `archive/legacy-main`) | History only — not the private product |

```mermaid
flowchart LR
  hub[UMLENR_hub]
  sim[lenr_sim_app]
  ara[LENR_ARA_Coming_soon]
  daq[DAQ_Coming_soon]
  purple[Purple_TUI_later]

  hub --> sim
  hub --> ara
  hub --> daq
  hub -.-> purple
```

## Safe to describe on the public hub

- Program pillars and **In Development** / **Coming soon** status chips
- Sim as public research preview **v0.4.4-beta** live (link child repo; do not paste full sim README)
- Contract ids the hub **registers** (e.g. `lenr-run-export-v1`; planned `lenr-ara-daq-sample-v1`)
- Trust planes: CI ≠ deploy ≠ runtime ≠ DAQ
- Later goals: Purple TUI, ARA↔Sim, DAQ data — **not** cutover gates
- GPL-3.0 program-wide

## Must not land on public UMLENR yet

- Private ARA / DAQ application trees, inventories, deploy secrets, DAQ credentials
- Closing or soft-pedaling `EQ-OPEN-*`
- Merging unfinished private code into the hub
- Treating `LENR_Math_Sim` as current Sim (ancestor only)

## Related

- [`../../README.md`](../../README.md) — program-hub README (draft omitted from this pack copy)
- [`LATER_GOALS.md`](LATER_GOALS.md) — Purple / ARA↔Sim / DAQ ladder
- [`TRUST_PLANES.md`](TRUST_PLANES.md) — security model
