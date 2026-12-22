# Apply hub README to UMLENR

**Status on this hub:** root program-hub README already landed on `main` (PR #3). Soft-archive is done. This note remains for operators who need the original apply recipe or the source draft.

**Draft (source, not copied here):** [`UMLENR_README.md` in `lenr_sim_app`](https://github.com/ConsciousEnergy/lenr_sim_app/blob/dev/LENR_SIM_APP_v2/docs/program/UMLENR_GOAL1_HUB_PACK/drafts/UMLENR_README.md) <!-- pragma: allowlist secret -->  
**Framing (Diadon):** UMLENR is the **encompassing program hub**. The LENR Sim App is **one pillar**, not the whole story. Do **not** publish a sim-app README with the title swapped — use the program-pillars draft.  
**Current child sim truth:** live Swarm `0.4.4-beta` (`/api/version`); tip-`main` / tip-`dev` markers `0.4.4-beta`.
**Sim visibility:** public — hub may link the sim repo as a child product after placeholder substitution  
**LENR_ARA / DAQ:** still not public — **Coming soon** (no private clone URL)  
**License:** GPL-3.0 · **ICCF pptx:** do not restore (PDF is enough)  
**PR policy:** do not open a new sim-app pack PR unless asked; keep this draft for the **public UMLENR** README when write access exists.

## Why this file exists

Cloud agents authenticated as `cursor[bot]` may hit forge push limits or secret-scanner false positives on the org login. A human (or token) with **write** access opens docs PRs. Pack drafts use placeholders so agent commits do not trip GHCR username secret scanners (brand / apex / owner login).

## Placeholders

| Token | Replace with |
|-------|----------------|
| `{{GITHUB_OWNER}}` | GitHub owner login for the program repos |
| `{{PROGRAM_BRAND}}` | Display brand (two words, as on the marketing site) |
| `{{PROGRAM_SITE}}` | `https://` + apex domain |

## Operator steps (write access required)

Historical recipe used for the hub README PR (soft-archive already done — do not retag):

```bash
git clone https://github.com/<GITHUB_OWNER>/UMLENR.git
cd UMLENR
git checkout -b docs/goal1-hub-readme

# Soft-archive tip first (recommended once per freeze) — ALREADY DONE on this repo
# git tag -a archive/pre-hub-$(date +%Y%m%d) -m "Freeze before docs-first hub README"
# git branch archive/legacy-main
# git push origin archive/legacy-main
# git push origin "archive/pre-hub-$(date +%Y%m%d)"

SRC=/path/to/lenr_sim_app/LENR_SIM_APP_v2/docs/program/UMLENR_GOAL1_HUB_PACK/drafts/UMLENR_README.md
# Set OWNER, BRAND, SITE then:
sed -e "s/{{GITHUB_OWNER}}/${OWNER}/g" \
    -e "s/{{PROGRAM_BRAND}}/${BRAND}/g" \
    -e "s|{{PROGRAM_SITE}}|${SITE}|g" \
    "$SRC" > README.md

git add README.md
git commit -m "docs(readme): stage In Development program hub"
git push -u origin docs/goal1-hub-readme
# Open PR against main
```

Also copy the rest of the Goal 1 pack into `docs/program/` per
[`../HUB_STAGING_RUNBOOK.md`](../HUB_STAGING_RUNBOOK.md).

Do **not** merge private `LENR_ARA` / DAQ application trees into UMLENR in this PR.
Do **not** paste a full sim-app product README as the hub root README.
