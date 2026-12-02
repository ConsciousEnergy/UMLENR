# Contributing to UMLENR (program hub)

Thank you for helping improve the Conscious Energy LENR **program hub**. This repository is docs-first: shared charter, schemas, registries, and release manifests. Child products (simulation application, LENR-ARA, DAQ) keep their own repos and contribution paths.

## Code of Conduct

By participating, you are expected to uphold our [Code of Conduct](CODE_OF_CONDUCT.md).

## Getting started

- Fork and clone this repository.
- Prefer editing under `docs/program/` for program docs, registries, and schemas.
- There is **no** application `requirements.txt` on hub `main`. Legacy Python trees live on [`archive/legacy-main`](https://github.com/ConsciousEnergy/UMLENR/tree/archive/legacy-main). <!-- pragma: allowlist secret -->

## How to contribute

1. Open or claim an issue (Project 6 themes welcome).
2. Branch from `main`.
3. Keep changes scoped: hub docs/schema PRs here; sim product work belongs in `lenr_sim_app`.
4. Do **not** merge private Sim or ARA application source into this hub.
5. Open a pull request with a clear summary.

## Pull request process

1. Update hub docs when you change registries, schemas, or program framing.
2. CI is a hub sanity check (structure, GPL-only license scrub, no committed `.env`).
3. Maintainers review and merge when ready.

## License

Contributions are under [GNU GPL-3.0](LICENSE). Do not introduce MIT (or other) license claims for program surfaces.
