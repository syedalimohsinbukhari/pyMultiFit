"""Created on May 26 12:41:00 2025"""

import nox

nox.options.default_venv_backend = "uv"
nox.options.reuse_venv = "yes"

# Python versions to test across (optional)
PYTHON_VERSIONS = ["3.10"]

# Define the locations to lint/test/format
CODE_LOCATIONS = ["src/pymultifit/", "src/tests/", "noxfile.py"]


@nox.session
def lint(session):
    """Format the code using Black and lint it using Pylint."""
    session.install(".", "black", "pylint")
    for path in CODE_LOCATIONS:
        session.run("black", path, "-C", "-l", "120", "-t", "py310")
    session.run("pylint", CODE_LOCATIONS[0], "--rcfile=./.pylintrc", "--fail-under=7")


@nox.session
def type_check(session):
    """Type-check the code using mypy."""
    session.install(".", "mypy", "pip")
    session.run("mypy", "--install-types", "--non-interactive", CODE_LOCATIONS[0])


@nox.session
def tests(session):
    """Run unit tests with pytest."""
    session.install(".", "pytest")
    session.run("pytest", "./src/tests/")  # adjust the path if needed
