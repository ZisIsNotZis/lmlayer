#!/usr/bin/env bash
# Provision a throwaway PostgreSQL + pgvector for the persistence check.
#
# Why this exists
# ---------------
# `tests/e2e.py` runs on the in-memory backend, so nothing in the default check
# exercises `db/pg.py`. The one thing that cannot be faked is a real server: the
# schema uses a pgvector column and an HNSW index, and `init()` is DDL.
#
# This script needs no root and no Docker. It downloads the distribution
# packages, unpacks them into a private directory, and runs `initdb` + `postgres`
# from there. Everything lives under $PGTMP and can be deleted at any time.
#
# It is deliberately not part of `tests/e2e.py`: the default check must stay
# offline-only and fast. Run it when you want the PostgreSQL evidence.
#
#   ./tests/pg_temp.sh start          # provision + start on a free port
#   eval "$(./tests/pg_temp.sh env)"  # export LMLAYER_PG_BASE and EMBEDDING_DIM
#
#   PGTMP=/tmp/lmlayer-pg-check ./tests/pg_temp.sh start   # dedicated dir per run
#   ./tests/pg_temp.sh stop           # stop the server (data survives)
#   ./tests/pg_temp.sh destroy        # stop and delete the data directory
#
# `env` exports the *server* DSN, not a working database: `e2e_pg.py` creates a
# database of its own for each run and drops only that one, so no existing
# database is ever cleaned. `DB` is deliberately not exported.
#
# Good neighbours: `start` is idempotent for its own cluster but refuses a port
# held by a server it did not launch, and `destroy` only deletes a $PGTMP that
# still carries this script's marker.
set -euo pipefail

PGTMP=${PGTMP:-/tmp/lmlayer-pg}
PGVER=${PGVER:-18}
# Derived, never overridable. `start`, `stop` and `destroy` must agree on one
# data directory that this script created; an externally supplied PGDATA could
# name another cluster's data, and `stop` would happily shut that one down.
# To use PostgreSQL you already run, do not use this script at all: point
# `LMLAYER_PG_BASE` at it and run `tests/e2e_pg.py`, which creates and drops
# only its own database.
PGDATA=$PGTMP/data
PGPORT=${PGPORT:-55432}
ROOT=$PGTMP/root
BIN=$ROOT/usr/lib/postgresql/$PGVER/bin

# Packages needed to run the extracted server on a plain host. Each one is a
# real dependency of the shipped binaries, not a guess: libpq for the client
# tools, ICU for collation, libnuma/liburing for the server.
DEBS=(libpq5 libicu78 libnuma1 liburing2)

lib_paths() {
    printf '%s:%s' "$ROOT/usr/lib/x86_64-linux-gnu" "$ROOT/usr/lib/postgresql/$PGVER/lib"
}

ensure_packages() {
    if [ -x "$BIN/postgres" ] && [ -x "$BIN/initdb" ]; then
        return
    fi
    echo "==> fetching PostgreSQL $PGVER + pgvector into $PGTMP (no root needed)"
    mkdir -p "$PGTMP/deb" "$ROOT"
    local pkgs=(postgresql-$PGVER postgresql-$PGVER-pgvector "${DEBS[@]}")
    ( cd "$PGTMP/deb" && apt-get download "${pkgs[@]}" >/dev/null )
    for d in "$PGTMP"/deb/*.deb; do dpkg -x "$d" "$ROOT"; done

    # Fail loudly here rather than with a cryptic loader error later.
    local missing
    missing=$(LD_LIBRARY_PATH=$(lib_paths) ldd "$BIN/postgres" 2>/dev/null | awk '/not found/{print $1}' | sort -u)
    if [ -n "$missing" ]; then
        echo "error: still missing shared libraries: $missing" >&2
        echo "       add the providing package to DEBS in $0" >&2
        exit 1
    fi
}

port_free() {
    ! (exec 3<>"/dev/tcp/127.0.0.1/$PGPORT") 2>/dev/null
}

# A cluster is *ours* only if its pid file lives in our PGDATA and names a live
# process listening on our PGPORT. Anything else on the port is somebody else's
# server, and pointing DB at it (and then dropping tables) would be data loss.
ours_running() {
    [ -f "$PGDATA/postmaster.pid" ] || return 1
    local pid port
    pid=$(sed -n 1p "$PGDATA/postmaster.pid")
    port=$(sed -n 4p "$PGDATA/postmaster.pid")
    [ -n "$pid" ] && [ "$port" = "$PGPORT" ] && kill -0 "$pid" 2>/dev/null
}

MARKER=.lmlayer-pg-provisioned

# Ownership is decided by *creation*, exactly once, and `start`, `stop` and
# `destroy` all consult it. There is no way to point them at a data directory
# this script did not create (PGDATA is derived from PGTMP, not an input):
# a caller-supplied path is either absent, in which case `start` creates it and
# records that fact, or present, in which case it must carry the marker.
# An earlier version wrote the marker into whatever directory the caller named
# and let `stop` take an arbitrary PGDATA - which meant a stray `stop` could shut
# down, and a `destroy` delete, a cluster this script never made.
require_owned() {
    if [ ! -e "$PGTMP" ]; then
        echo "error: $PGTMP does not exist; nothing created by this script there." >&2
        echo "       Start one first:  PGTMP=$PGTMP $0 start" >&2
        exit 1
    fi
    if [ ! -f "$PGTMP/$MARKER" ]; then
        echo "error: $PGTMP was not created by this script; refusing to touch it." >&2
        echo "       Use a new path:  PGTMP=/tmp/lmlayer-pg-$(date +%s) $0 start" >&2
        exit 1
    fi
}

claim_dir() {
    if [ -e "$PGTMP" ]; then
        require_owned
        return 0
    fi
    mkdir -p "$(dirname "$PGTMP")"
    mkdir "$PGTMP"
    {
        echo "created_by=$0"
        echo "created_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "host=$(hostname 2>/dev/null || echo unknown)"
        echo "pgdata=$PGDATA"
    } > "$PGTMP/$MARKER"
}

start() {
    claim_dir
    ensure_packages
    if [ -f "$PGDATA/postmaster.pid" ] && port_free; then
        # stale pid from a killed container/host
        rm -f "$PGDATA/postmaster.pid"
    fi
    if ! port_free; then
        if ours_running; then
            echo "==> PostgreSQL already answering on $PGPORT (this cluster)"
            return
        fi
        echo "error: 127.0.0.1:$PGPORT is in use by a server that is not" >&2
        echo "       $PGDATA. Refusing to reuse it: the check creates databases there." >&2
        echo "       Pick a free port: PGPORT=55440 $0 start" >&2
        exit 1
    fi
    if [ ! -f "$PGDATA/PG_VERSION" ]; then
        echo "==> initdb in $PGDATA"
        mkdir -p "$PGDATA"
        LD_LIBRARY_PATH=$(lib_paths) "$BIN/initdb" -D "$PGDATA" -U postgres --auth=trust >/dev/null
    fi
    echo "==> starting PostgreSQL on 127.0.0.1:$PGPORT"
    LD_LIBRARY_PATH=$(lib_paths) "$BIN/pg_ctl" -D "$PGDATA" -l "$PGTMP/server.log" \
        -o "-p $PGPORT -k /tmp -c listen_addresses=127.0.0.1" -w start >/dev/null
    echo "==> ready; log: $PGTMP/server.log"
}

stop() {
    require_owned
    if [ ! -f "$PGDATA/postmaster.pid" ]; then
        echo "==> not running"
        return 0
    fi
    if ! ours_running; then
        echo "error: $PGTMP/data is not a live cluster of this script" >&2
        echo "       (no pid, or it names another port). Not stopping it." >&2
        return 1
    fi
    # `set -e` is disabled for the whole body of a function used in an `if`
    # condition, so the status of `pg_ctl` has to be captured and returned
    # explicitly. Relying on `set -e` here let a failed shutdown be followed by
    # a successful `echo`, and `stop` then returned 0 - which let `destroy`
    # delete a cluster that was still running.
    local rc=0
    LD_LIBRARY_PATH=$(lib_paths) "$BIN/pg_ctl" -D "$PGDATA" -m fast -w stop >/dev/null || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "error: pg_ctl stop failed with exit $rc" >&2
        return "$rc"
    fi
    echo "==> stopped (data kept in $PGDATA)"
    return 0
}

destroy() {
    require_owned
    case "$PGDATA" in
        "$PGTMP"/*) ;;
        *) echo "error: PGDATA ($PGDATA) is not inside $PGTMP; refusing" >&2; exit 1 ;;
    esac

    # Deleting a data directory out from under a running server is how a
    # cluster gets corrupted, so deletion is conditional on a *confirmed*
    # shutdown. `stop` returning non-zero - `pg_ctl` failed, or the pid file
    # names a cluster on another port - aborts before anything is removed.
    if ! stop; then
        echo "error: could not stop the cluster cleanly; refusing to delete" >&2
        echo "       $PGTMP. Check $PGTMP/server.log, then retry." >&2
        exit 1
    fi
    # A `stop` that found no pid file is not by itself proof the server is
    # down, so check the port too before removing anything.
    if ours_running; then
        echo "error: the server still answers on $PGPORT; refusing to delete" >&2
        echo "       $PGTMP. Stop it by hand, then retry." >&2
        exit 1
    fi
    rm -rf "$PGTMP"
    echo "==> removed $PGTMP"
}

env() {
    # A *server* DSN, not a working database. e2e_pg.py creates a database of
    # its own for the run and drops only that one, so it never writes into, or
    # cleans, anything that already exists. `DB` is deliberately not exported:
    # pointing the service at the server's `postgres` database by default is
    # exactly the accident this avoids.
    echo "export LMLAYER_PG_BASE='postgresql+asyncpg://postgres@127.0.0.1:$PGPORT/postgres'"
    # Double-quoted so `eval` performs the expansion: a caller who exported
    # EMBEDDING_DIM beforehand wins, an unset one becomes 64. The old
    # single-quoted form handed the literal text ${EMBEDDING_DIM:-64} to the
    # check, which died in `int()`.
    echo 'export EMBEDDING_DIM="${EMBEDDING_DIM:-64}"'
    echo "export PGPORT='$PGPORT'"
}

case "${1:-}" in
    start) start ;;
    stop) stop ;;
    destroy) destroy ;;
    env) env ;;
    *) echo "usage: $0 {start|stop|destroy|env}" >&2; exit 2 ;;
esac
