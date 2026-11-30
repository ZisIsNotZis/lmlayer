"""Offline host deployment acceptance. See docs/private-deployment.md for invocation."""

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

import asyncpg

from application_gateway import authenticated_gateway, read_state, synthetic_services, TOKEN, write_turns
from client_release import serve

ROOT = Path(__file__).resolve().parents[1]
PASSWORD = "synthetic-private-db-password"
ADMIN_PASSWORD = "synthetic-cluster-admin-password"


def clean_env():
    return {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "SYSTEMROOT") if k in os.environ} | {
        "LC_ALL": "C", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
    }


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@asynccontextmanager
async def running(argv, env, log, stop_signal, cwd):
    with log.open("w+") as output:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            yield proc
        except BaseException:
            print(f"--- {log.name} ---\n{log.read_text()}", file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.send_signal(stop_signal)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise AssertionError(f"{log.name}: did not shut down\n{log.read_text()}") from None
            if proc.returncode not in (0, -stop_signal):
                raise AssertionError(f"{log.name}: exit {proc.returncode}\n{log.read_text()}")


async def await_ready(proc, probe):
    async with asyncio.timeout(12):
        while proc.poll() is None:
            try:
                return await probe()
            except (OSError, asyncpg.CannotConnectNowError):
                await asyncio.sleep(.05)
    raise AssertionError(f"service exited before becoming ready ({proc.returncode})")


@asynccontextmanager
async def postgres(bin_dir, data, port, log):
    async with running([str(bin_dir / "postgres"), "-D", str(data), "-h", "127.0.0.1", "-p", str(port),
                        "-c", "unix_socket_directories="], clean_env(), log, signal.SIGINT, log.parent) as proc:
        await (await await_ready(proc, lambda: asyncpg.connect(
            host="127.0.0.1", port=port, user="fixture_admin", password=ADMIN_PASSWORD, database="postgres",
        ))).close()
        yield


def init_cluster(bin_dir, data, scratch):
    pwfile = scratch / "fixture-pw"
    pwfile.write_text(ADMIN_PASSWORD + "\n")
    try:
        result = subprocess.run([str(bin_dir / "initdb"), "-D", str(data), "-U", "fixture_admin",
                                 "--pwfile", str(pwfile), "--auth=scram-sha-256", "--encoding=UTF8"],
                                cwd=scratch, env=clean_env(), timeout=30, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
    finally:
        pwfile.unlink()


async def setup_database(port):
    async def connect(db):
        return await asyncpg.connect(host="127.0.0.1", port=port, user="fixture_admin",
                                     password=ADMIN_PASSWORD, database=db)

    conn = await connect("postgres")
    try:
        await conn.execute(f"CREATE ROLE lmlayer LOGIN PASSWORD '{PASSWORD}'")
        await conn.execute("CREATE DATABASE lmlayer OWNER lmlayer")
        version = await conn.fetchval("SHOW server_version")
    finally:
        await conn.close()
    conn = await connect("lmlayer")
    try:
        await conn.execute("CREATE EXTENSION vector")
        vector = await conn.fetchval("SELECT extversion FROM pg_extension WHERE extname='vector'")
    finally:
        await conn.close()
    print(f"PASS fresh loopback PostgreSQL {version}, pgvector {vector}, dedicated non-superuser app role")


def render_config(scratch, settings):
    template = (ROOT / ".env.private.example").read_text()
    lines = [f"{key}='{settings[key]}'" if (key := line.partition("=")[0]) in settings else line
             for line in template.splitlines()]
    path = scratch / ".env.private"
    path.touch(mode=0o600)
    path.write_text("\n".join(lines) + "\n")
    return path


def layer_command(config, socket_dir):
    return [sys.executable, "-m", "private_deploy", "--env-file", str(config), "--socket-dir", str(socket_dir)]


def refuses_start(config, socket_dir, message):
    result = subprocess.run(layer_command(config, socket_dir), cwd=ROOT, env=clean_env(),
                            capture_output=True, text=True, timeout=6)
    assert result.returncode == 2 and message in result.stderr, result.stderr


@asynccontextmanager
async def layer(config, socket_dir, log):
    # Load the repo command, from the repo, not an in-process import of app.py.
    argv = layer_command(config, socket_dir)
    path = socket_dir / "lmlayer.sock"
    async with running(argv, clean_env(), log, signal.SIGTERM, ROOT) as proc:
        async def probe():
            # Only succeeds after Uvicorn takes ownership of the bound socket.
            if "Application startup complete" not in log.read_text():
                raise OSError("not ready")
            _, writer = await asyncio.open_unix_connection(path)
            writer.close()
            await writer.wait_closed()

        await await_ready(proc, probe)
        assert stat.S_IMODE(socket_dir.stat().st_mode) == 0o700
        assert stat.S_ISSOCK(path.stat().st_mode) and stat.S_IMODE(path.stat().st_mode) == 0o600
        yield path


async def main(bin_dir, scratch, runtime):
    data, port = runtime / "pgdata", free_port()
    sdir = runtime / "socket"
    sdir.mkdir(mode=0o700)
    init_cluster(bin_dir, data, scratch)
    model, callback, executions, choices, content_seen = synthetic_services()
    async with serve(model) as backend, serve(callback) as callback_url:
        config = render_config(scratch, {
            "DB": f"postgresql+asyncpg://lmlayer:{PASSWORD}@127.0.0.1:{port}/lmlayer",
            "MODEL": json.dumps({"fake": {"cost": 1, "instances": {backend: 1}}}),
            "APP_TOOL_URL": callback_url + "/lookup", "APP_TOOL_TOKEN": TOKEN,
        })
        # A copied but unedited file must not silently fall back to local storage.
        refuses_start(ROOT / '.env.private.example', sdir, 'DB must name a PostgreSQL database')
        sdir.chmod(0o755)
        refuses_start(config, sdir, 'mode 0700')
        sdir.chmod(0o700)
        unsafe = scratch / 'disabled-profile-check.env'
        for name, value in (('TOOL', 'python'), ('SEARCH_URL', backend)):
            unsafe.write_text(config.read_text().replace(f'\n{name}=\n', f'\n{name}={value}\n'))
            refuses_start(unsafe, sdir, f'{name} must be empty')
        assert not (sdir / 'lmlayer.sock').exists()
        print('PASS missing DB, unsafe feature settings and non-private socket directory prevent startup')

        async with authenticated_gateway(sdir / 'lmlayer.sock') as gateway:
            async with postgres(bin_dir, data, port, scratch / 'pg-first.log'):
                await setup_database(port)
                async with layer(config, sdir, scratch / 'layer-first.log'):
                    refuses_start(config, sdir, 'already owns this socket directory')
                    url, http, _, clients = gateway
                    assert (await http.get(url + '/v1/usage')).status_code == 401
                    assert (await http.post(url + '/v1/embeddings', headers={
                        'Authorization': f'Bearer {clients[0].api_key}'}, json={})).status_code == 404
                    print('PASS private mode-0600 socket; duplicate startup refused; gateway requires login and hides document writes')
                    await write_turns(clients, executions, choices, content_seen)
                    await read_state(*gateway, executions, choices)
            print('Stopped lmlayer and PostgreSQL; reopening the same PostgreSQL data directory')
            async with postgres(bin_dir, data, port, scratch / 'pg-restart.log'), layer(
                config, sdir, scratch / 'layer-restart.log',
            ):
                await read_state(*gateway, executions, choices)
                print('PASS same gateway and SDK clients read back after both restarts; no new model or callback calls')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pg-bin", required=True, type=Path, help="local PostgreSQL bin directory with pgvector installed")
    parser.add_argument("--runtime-dir", type=Path, help="parent for PGDATA and Unix socket; defaults to repo .tmp")
    args = parser.parse_args()
    bin_dir = args.pg_bin.resolve()
    if not all(os.access(bin_dir / binary, os.X_OK) for binary in ("initdb", "postgres")):
        parser.error("--pg-bin must contain executable initdb and postgres")
    scratch_dir = ROOT / ".tmp"
    scratch_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="private-deploy-", dir=scratch_dir) as directory, TemporaryDirectory(
        prefix="lmp-", dir=args.runtime_dir or scratch_dir,
    ) as runtime:
        if stat.S_IMODE(Path(runtime).stat().st_mode) != 0o700:
            parser.error("runtime filesystem must support 0700 and Unix sockets; on WSL use --runtime-dir /tmp")
        asyncio.run(main(bin_dir, Path(directory), Path(runtime)))
