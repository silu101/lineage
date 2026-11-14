"""Plain-text rendering of a family tree."""

from __future__ import annotations

from .schema import Tree

LABELS = {
    "holds_up": "HOLDS UP",
    "drifted": "DRIFTED",
    "not_supported": "NOT SUPPORTED",
    "no_source": "NO SOURCE",
    "no_access": "SOURCE MISSING",
}


def render(tree: Tree) -> str:
    out = [f"Claim: \"{tree.root_claim}\"", f"Status: {LABELS[tree.status]}", ""]
    for i, node in enumerate(tree.nodes):
        s = node.source
        tag = " [original data]" if s.is_original_data else ""
        tag += " [RETRACTED]" if s.retracted else ""
        scope = ", abstract only" if s.text_scope == "abstract" else ""
        out.append(f"{'  ' * node.depth}[{i + 1}] {s.title}{tag} ({s.kind}, {s.date or 'undated'}{scope})")
        if s.url:
            out.append(f"{'  ' * node.depth}    {s.url}")
        out.append(f"{'  ' * node.depth}    \"{node.claim.text}\"")
        for link in (l for l in tree.links if l.child == i):
            pad = "  " * node.depth + "    "
            esc = ", escalated" if link.escalated else ""
            out.append(f"{pad}-> {link.verdict.value} ({link.confidence:.0%}, {link.judge}{esc})")
            for d in link.drift:
                out.append(f"{pad}   ! {d.kind}: {d.detail} [{d.basis.value}]")
    if tree.notes:
        out += ["", "Notes:"] + [f"  - {n}" for n in tree.notes]
    return "\n".join(out)
