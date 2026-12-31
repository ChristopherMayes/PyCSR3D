#!/usr/bin/env python3
"""
Write docs/generated/api.md from the docstrings of csr3d.

  python docs/generate_api.py

It parses the source and does not import it, so it needs only the standard library. The page is committed, and the
documentation workflow checks that it is current.
"""

import ast
import inspect
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent

# The public functions, in the order of the page
MODULES = [
    ("csr3d.steady_state", "Forces of a ParticleGroup", ["SteadyStateCSR3D"]),
    ("csr3d.wake", "Green functions on a mesh", ["green_mesh", "IGF_z"]),
    (
        "csr3d.particles",
        "Sum over particles",
        ["particle_wake", "particle_force", "particle_fields"],
    ),
    ("csr3d.convolution", "Convolution", ["fftconvolve3"]),
    (
        "csr3d.core",
        "Potentials and forces of a point charge",
        [
            "psi_s",
            "psi_x",
            "psi_y",
            "psi_phi",
            "psi_xhat",
            "Es_case_B",
            "Fx_case_B",
            "Fy_case_B",
            "alpha",
        ],
    ),
    ("csr3d.dist", "Densities", ["lambda_gauss3", "lambda_gauss3_prime"]),
    ("csr3d.csr1d", "One-dimensional wake", ["csr1d_steady_state_kick_calc"]),
]


def entry(name, node, level=3, owner=None):
    """Heading, signature and docstring of a function, method or property, or of a class with its public methods"""
    full = f"{owner}.{name}" if owner else name
    label = full.replace("_", "-").replace(".", "-").lower()
    out = [f"(api-{label})=", f"{'#' * level} `{full}`", ""]
    methods = []
    if isinstance(node, ast.ClassDef):
        methods = [n for n in node.body if isinstance(n, ast.FunctionDef)]
        signature = arguments(next(n for n in methods if n.name == "__init__"))
        methods = [n for n in methods if not n.name.startswith("_")]
    else:
        signature = arguments(node) if owner else ast.unparse(node.args)
    if any(getattr(d, "id", "") == "property" for d in node.decorator_list):
        out += ["Property", ""]
    else:
        out += ["```python", f"{name}({signature})", "```", ""]
    doc = inspect.cleandoc(ast.get_docstring(node) or "")
    if doc:
        out += ["```text", *[line.rstrip() for line in doc.splitlines()], "```", ""]
    for method in methods:
        out += entry(method.name, method, level + 1, name)
    return out


def arguments(method):
    """The arguments of a method without self"""
    return ast.unparse(method.args).removeprefix("self").removeprefix(", ")


def main():
    out = [
        "---",
        "title: Python reference",
        "---",
        "",
        "% Written by docs/generate_api.py from the docstrings. Do not edit.",
        "",
        "The functions of `csr3d.core` are numba ufuncs, so they take arrays. Their positions are scaled: x/ρ, y/ρ and "
        "z/2ρ. In the docstrings, Ref[1] and Ref[X] are the paper of Cai and Ding [@cai2020].",
        "",
    ]
    for module, title, names in MODULES:
        path = ROOT / (module.replace(".", "/") + ".py")
        nodes = {
            n.name: n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        }
        out += [f"## {title}", "", f"Module `{module}`.", ""]
        for name in names:
            out += entry(name, nodes[name])
    target = ROOT / "docs" / "generated" / "api.md"
    target.parent.mkdir(exist_ok=True)
    target.write_text("\n".join(out).rstrip() + "\n")


if __name__ == "__main__":
    main()
