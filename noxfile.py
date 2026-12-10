"""Task runner: `nox -s lint tests`, `nox -s spark`, `nox -s bench`, `nox -s demo`."""

import nox

nox.options.sessions = ["lint", "tests"]
nox.options.default_venv_backend = "uv"
PY = "3.12"


@nox.session(python=PY)
def lint(session):
    session.install("ruff")
    session.run("ruff", "check", "src", "tests")


@nox.session(python=PY)
def tests(session):
    """Encodings, LSH, label-free EM, both attacks, linkage-unit API (~10 s)."""
    session.install("-e", ".[dev]")
    session.run("pytest", "-m", "not spark", *session.posargs)


@nox.session(python=PY)
def spark(session):
    """Spark candidate generation must equal the single-node LSH exactly."""
    session.install("-e", ".[spark,dev]")
    session.run("pytest", "-m", "spark", *session.posargs)


@nox.session(python=PY)
def bench(session):
    """Privacy/utility table + Spark scale run -> reports/bench.json."""
    session.install("-e", ".[spark]")
    session.run("pprl", "bench", *session.posargs)


@nox.session(python=PY)
def demo(session):
    """Two hospitals encode locally; the linkage unit links files it cannot read."""
    session.install("-e", ".")
    session.run("pprl", "generate", "--n", "3000", "--out", "data")
    secret = "data/shared.secret"
    session.run("python", "-c", f"import secrets; open('{secret}', 'wb').write(secrets.token_hex(32).encode())")
    for side in ("a", "b"):
        session.run("pprl", "encode", "--input", f"data/hospital_{side}.csv", "--secret-file", secret,
                    "--out", f"data/enc_{side}.json")
    session.run("pprl", "link", "--a", "data/enc_a.json", "--b", "data/enc_b.json", "--out", "data/links.json",
                "--truth", "data/truth.json")
