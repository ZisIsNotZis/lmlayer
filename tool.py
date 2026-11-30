"""Tool execution helpers and TypedDict schemas describing external functions.

`doTool` runs a configured tool by spawning a subprocess and returns its exit code
and captured stdout/stderr. The `TOOL` table provides schema-like metadata used by callers.
"""

from asyncio import create_subprocess_exec, wait_for
from os import environ, getenv
from typing import TypedDict


class Property(TypedDict):
    type: str
    description: str


class Parameters(TypedDict):
    type: str
    properties: dict[str, Property]
    required: list[str]


class Function(TypedDict):
    name: str
    program: str
    description: str
    parameters: Parameters
    arguments: str


class Tool(TypedDict):
    type: str
    function: Function


class ToolNotEnabled(Exception):
    """Raised for a tool name this deployment does not offer.

    A named class rather than `KeyError`: the caller reports the *class* to the
    model as the reason a tool failed, and `KeyError` would also be what a
    missing entry in the program table looks like — two different causes, and
    only one of them is the model's or the caller's mistake.
    """


def toolArgv(tool: str, arg: str) -> list[str]:
    """The exact argv one tool call runs.

    A `program` string is the interpreter invocation *up to* the place the
    model's code belongs; the code is appended after it as one more argument.
    Nothing else is added.

    The previous version appended a hard-coded `-c` as well, on top of program
    strings that already end in `-c`, so a `python` call ran
    `ipython -c -c '<code>'`. For an interpreter where `-c` takes its value,
    that executes the literal text `-c` and never runs the model's code —
    measured, `python3 -c -c 'print(1)'` is `NameError: name 'c' is not
    defined`, exit 1 — so the model's code did not run and the failure it saw
    was about the flag rather than about its own code. (IPython was not
    available to measure on this host; that is the shape of the defect, not a
    claim about IPython's exit status.) The `bash` entries happened to survive
    it, because bash re-reads a second `-c` as an option, which is why a check
    that only looked for *some* result did not see the defect.

    This is a function rather than an expression inside `doTool` so the argv is
    something a test can assert directly, instead of a claim about how one
    interpreter on one host behaves.
    """
    return TOOL[tool]['function']['program'].split() + [arg]


def toolEnv() -> dict[str, str]:
    """Forward the runtime environment explicitly needed by an opted-in tool."""
    names = {'PATH', 'HOME', 'LANG', 'LC_ALL', 'TZ', 'TERM', 'TMPDIR', 'USER', 'LOGNAME', 'SHELL', 'PWD'}
    names.update(i.strip().upper() for i in getenv('TOOL_ENV_PASS', '').split(',') if i.strip())
    return {k: v for k, v in environ.items() if k.upper() in names}


async def doTool(tool: str, arg: str) -> dict[str, int | str]:
    """Execute a configured tool program with `arg` and capture output.

    Returns a dict with keys: `code` (exit code or 'timeout'), `stdout`, and `stderr`.
    The subprocess gets `toolEnv()`, not this service's whole environment.
    """
    process = await create_subprocess_exec(*toolArgv(tool, arg), stdout=-1, stderr=-1, env=toolEnv())
    assert process.stdout and process.stderr
    try:
        res = await wait_for(process.wait(), 60)
    except TimeoutError:
        process.kill()
        res = 'timeout'
    return {'code': res, 'stdout': (await process.stdout.read()).decode(errors='replace'), 'stderr': (await process.stderr.read()).decode(errors='replace')}

TOOL = {
    'python': Tool(type='function', function=Function(name='python', program='docker run --rm ipython/ipython ipython -c', description='Run code in python with 60s timeout and return stdout with stderr.', parameters=Parameters(type='object', properties={'arg': Property(type='string', description='The argument.')}, required=['arg']), arguments='')),
    'docker/python': Tool(type='function', function=Function(name='docker/python', program='ipython -c', description='Run code in python with 60s timeout and return stdout with stderr.', parameters=Parameters(type='object', properties={'arg': Property(type='string', description='The argument.')}, required=['arg']), arguments='')),
    'bash': Tool(type='function', function=Function(name='bash', program='docker run --rm ipython/ipython bash -c', description='Run a bash command with 60s timeout and return stdout with stderr.', parameters=Parameters(type='object', properties={'arg': Property(type='string', description='The argument.')}, required=['arg']), arguments='')),
    'docker/bash': Tool(type='function', function=Function(name='docker/bash', program='bash -c', description='Run a bash command with 60s timeout and return stdout with stderr.', parameters=Parameters(type='object', properties={'arg': Property(type='string', description='The argument.')}, required=['arg']), arguments='')),
}
