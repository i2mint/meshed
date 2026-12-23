# About this build

This documentation was built on **2026-12-23 15:35 UTC** from commit 4279388 on branch master, for **meshed 0.1.193** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 42793882ad47805fccb9e15256d72b507a7db8d4 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/meshed         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/meshed                                                                 |
| Run          | 51369945057                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 42793882ad47805fccb9e15256d72b507a7db8d4 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.28  |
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

Latest release: 0.1.193, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/meshed && cd meshed
git checkout 42793882ad47805fccb9e15256d72b507a7db8d4
pip install "epythet==0.2.28"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
