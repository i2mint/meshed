# About this build

This documentation was built on **2026-12-23 15:01 UTC** from commit 6410721 on branch master, for **meshed 0.1.191** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.191) is behind the latest release on PyPI (0.1.192): `pip install meshed` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 64107210420b65aabdc51659479515344c1684a2 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/meshed         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/meshed                                                                 |
| Run          | 51362369648                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 64107210420b65aabdc51659479515344c1684a2 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme pydata_sphinx_theme) |
| accent        | #486300                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.1.192, newer than the documented version (0.1.191).

## Reproduce

```bash
git clone https://github.com/i2mint/meshed && cd meshed
git checkout 64107210420b65aabdc51659479515344c1684a2
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
