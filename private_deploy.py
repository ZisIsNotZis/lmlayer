"""Single-worker entry point for one private application; see docs/private-deployment.md."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import stat
from urllib.parse import urlsplit

from dotenv import load_dotenv
import uvicorn


def http_url(value):
    try:
        url = urlsplit(value)
        return url.scheme in ('http', 'https') and url.hostname and not url.username and url.password is None
    except ValueError:
        return False


def configure():
    try:
        db = urlsplit(os.environ.get('DB', ''))
        if db.scheme != 'postgresql+asyncpg' or not db.hostname or len(db.path) < 2:
            raise ValueError
    except ValueError:
        raise ValueError('DB must name a PostgreSQL database (postgresql+asyncpg://...)') from None

    try:
        models = json.loads(os.environ.get('MODEL', ''))
        if not isinstance(models, dict) or not models:
            raise ValueError
        for config in models.values():
            instances = config['instances']
            if not isinstance(instances, dict) or not instances or any(
                not http_url(url) or type(slots) is not int or slots < 1 for url, slots in instances.items()
            ):
                raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError('MODEL must be a JSON model map with HTTP(S) instance URLs and positive integer slots') from None

    for name in ('TOOL', 'SEARCH_URL'):
        if os.environ.get(name, ''):
            raise ValueError(f'{name} must be empty for private deployment')
        os.environ[name] = ''  # never inherit the development defaults

    if os.environ.get('APP_TOOL_URL') and (
        not http_url(os.environ['APP_TOOL_URL'])
        or not os.environ.get('APP_TOOL_TOKEN', '').strip()
        or not os.environ.get('APP_TOOL_USER_HEADER', 'x-lmlayer-user').strip()
    ):
        raise ValueError('APP_TOOL_URL needs an HTTP(S) URL, APP_TOOL_TOKEN and an end-user header')


@contextmanager
def private_socket(directory):
    import fcntl

    directory = directory.resolve(strict=True)
    info = directory.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError('socket directory must be owned by this service user and mode 0700')
    path = directory / 'lmlayer.sock'
    with (directory / '.lmlayer.lock').open('a') as lock, socket.socket(socket.AF_UNIX) as listener:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('lmlayer already owns this socket directory') from None
        # A killed instance releases the lock. Only replace a socket in this
        # dedicated directory, never a regular file or another service's path.
        if path.exists() or path.is_symlink():
            if not stat.S_ISSOCK(path.lstat().st_mode):
                raise ValueError('lmlayer.sock exists and is not a socket')
            path.unlink()
        listener.bind(str(path))
        try:
            path.chmod(0o600)
            listener.listen(128)
            yield listener
        finally:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--socket-dir', type=Path, help='dedicated local mode-0700 runtime directory')
    mode.add_argument('--container', action='store_true', help='listen on container TCP 8000; never publish this port')
    parser.add_argument('--env-file', type=Path, help='settings file (values override the process environment)')
    args = parser.parse_args()
    try:
        if args.env_file:
            if not args.env_file.is_file():
                raise ValueError('settings file does not exist')
            load_dotenv(args.env_file, override=True, interpolate=False)
        configure()
        server = uvicorn.Server(uvicorn.Config(
            'app:app', host='0.0.0.0' if args.container else '127.0.0.1', port=8000,
            workers=1, proxy_headers=False, access_log=False, timeout_graceful_shutdown=30,
        ))
        if args.container:
            server.run()
        else:
            with private_socket(args.socket_dir) as listener:
                server.run(sockets=[listener])
    except (OSError, ValueError) as exc:
        parser.exit(2, f'private deployment: {exc}\n')
    return 0 if server.started else 1


if __name__ == '__main__':
    raise SystemExit(main())
