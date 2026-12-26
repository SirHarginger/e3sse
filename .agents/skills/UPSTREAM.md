# Upstream Agent Skills

Source:
https://github.com/github/awesome-copilot

Pinned source commit used by the most recent bootstrap:

d7e4ad98ed8fd72e4744ee604e6277eb36748fe2

Vendored skills:

- acquire-codebase-knowledge
- poka-yoke

Review upstream changes before updating vendored skills.

## Paper and repository skills (added 2026-12-25)

| Skills | Source | Commit | License | Changes |
|---|---|---|---|---|
| `scientific-visualization`, `scientific-writing`, `peer-review`, `matplotlib` | https://github.com/K-Dense-AI/scientific-agent-skills | `e4e38c16181e688f379e7fbe287a9fae882b447d` | MIT | none |
| `create-readme`, `lean-comments` | https://github.com/github/awesome-copilot | `72b50b3a8e3730d0d4f715cb8202740894414f74` | MIT | none |

Reviewed before installation: no network, credential, subprocess or dynamic-code use.
Not installed: `scientific-schematics` (paid image API) and the BGPT paper-research agent
(biomedical, sends queries to a third-party server).
