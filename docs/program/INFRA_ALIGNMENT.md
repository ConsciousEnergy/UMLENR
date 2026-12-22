# Infrastructure alignment (hub → LENR-Sim reference)

LENR-Sim owns the **working** Docker Swarm + Ansible + Traefik + Terraform +
Cloudflare stack. UMLENR documents the program and **links** those runbooks.
Do not fork conflicting inventories or confirm strings into UMLENR.

## Reference docs (in `lenr_sim_app`)

| Topic | Path |
|-------|------|
| Current truth / version trains | `AGENTS.md` |
| Three-node Swarm topology (diagram SOT) | `LENR_SIM_APP_v2/docs/v0.3.8-beta/THREE_NODE_SWARM_TOPOLOGY.md` |
| Two-KVM2 learning map | `LENR_SIM_APP_v2/docs/v0.3.8-beta/TWO_KVM2_SWARM_TOPOLOGY.md` |
| Hands-on operator lab | `LENR_SIM_APP_v2/docs/v0.3.8-beta/SWARM_OPERATOR_LAB.md` |
| Unlock checklist | `LENR_SIM_APP_v2/docs/v0.3.8-beta/FULL_STACK_BUILD_UNLOCK.md` |
| Dual-KVM2 readiness | `LENR_SIM_APP_v2/docs/v0.3.8-beta/DUAL_KVM2_SWARM_READINESS.md` |
| Staging dry-run (historical) | `LENR_SIM_APP_v2/docs/v0.3.8-beta/STAGING_SWARM_DRY_RUN.md` |
| DNS decisions | `LENR_SIM_APP_v2/docs/v0.3.8-beta/DNS_AND_HOSTINGER_DECISIONS.md` |
| Public cutover (done 2026-10-31; live train now 0.4.4-beta) | `LENR_SIM_APP_v2/docs/v0.3.9-beta/SWARM_PUBLIC_CUTOVER.md` |
| Runtime manifest | `LENR_SIM_APP_v2/docs/v0.4.3-beta/RUNTIME_MANIFEST.md` |
| IaC tree | `LENR_SIM_APP_v2/infrastructure/{ansible,terraform,scripts}/` |

## Confirm strings (do not paraphrase)

| Stage | Env | Status |
|-------|-----|--------|
| Staging Swarm | `CONFIRM_SWARM_0_3_8=I_STAGING_0_3_8` | Historical |
| Public Swarm + Pages | `CONFIRM_SWARM_0_3_9=I_CUTOVER_0_3_9` | Cutover done; do not re-arm without a new window |

## Hostinger roles (pointer only)

| Role | VM | IP |
|------|----|----|
| Public Swarm share manager (Traefik SPA + API) | `1280333` | `185.211.4.66` |
| Dedicated CI (`lenr-ci-1`) — never Swarm | `2012566` | `45.93.100.251` |
| Swarm worker + observability | `2071323` | `31.220.55.113` |

Hub docs should repeat this table only as a **pointer**; inventory audits stay
in `lenr_sim_app` ops PRs.

## Alignment rule for future children

When Proteus or conscious.energy Astro need hosting:

1. Prefer Cloudflare Pages for static frontends.
2. Prefer LENR-Sim Traefik patterns for any API edge.
3. Never attach GitHub Actions runners that execute untrusted PR code to hosts
   holding production volumes or DAQ credentials.
