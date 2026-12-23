# About this build

This documentation was built on **2026-12-23 15:06 UTC** from commit fcf27c5 on branch master, for **meshed 0.1.192** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | fcf27c5937a2d885e1c039ec49163492e3fcb976 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/meshed         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/meshed                                                                 |
| Run          | 51363720939                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | fcf27c5937a2d885e1c039ec49163492e3fcb976 (in the history of the built commit) |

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

Latest release: 0.1.192, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/meshed && cd meshed
git checkout fcf27c5937a2d885e1c039ec49163492e3fcb976
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
