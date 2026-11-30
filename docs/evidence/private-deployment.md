# Private deployment acceptance — host replay

**Result:** the documented POSIX startup command works against a fresh PostgreSQL/pgvector instance. Two authenticated synthetic accounts keep distinct histories and balances after restarting **both** lmlayer and PostgreSQL. The existing gateway process and SDK clients are reused for the post-restart reads.

## Reproduce

Run the [offline host command](../private-deployment.md#reproduce-the-host-acceptance-offline) from the repository root with PostgreSQL 18 + pgvector and the repository's Python requirements plus OpenAI SDK already installed. The test creates random, run-owned directories, binds its own PostgreSQL on loopback, and installs pgvector as the DB operator. The application connects with its own authenticated database owner role (not a PostgreSQL superuser). The test renders a synthetic copy of `.env.private.example` and starts `python -m private_deploy --env-file … --socket-dir …` in a separate process; it does not substitute an in-process app fixture for the lmlayer listener.

This run used Python 3.12.16, OpenAI SDK 3.60.0, Uvicorn 0.55.0, PostgreSQL 18.6 and pgvector 0.8.7. PostgreSQL packages were already present and reused read-only; no package download. On this WSL checkout `/mnt/d` does not support the Unix socket or the necessary directory modes. The run used `--runtime-dir /tmp` for the short-lived mode-`0700` runtime directory; rendered settings and logs were under `.tmp/`. The temporary database, socket directory and `.tmp/` scratch were removed after the run.

```text
PASS missing DB, unsafe feature settings and non-private socket directory prevent startup
PASS fresh loopback PostgreSQL 18.6 (Ubuntu 18.6-3build2), pgvector 0.8.7, dedicated non-superuser app role
PASS private mode-0600 socket; duplicate startup refused; gateway requires login and hides document writes
PASS authenticated JSON and SSE: unbuffered SSE, one callback per turn, order scope enforced
PASS same client identity hint and session ID: separate histories and balances (86, 72)
Stopped lmlayer and PostgreSQL; reopening the same PostgreSQL data directory
PASS same client identity hint and session ID: separate histories and balances (86, 72)
PASS same gateway and SDK clients read back after both restarts; no new model or callback calls
```

The model fixture waits for the real SDK to receive text before sending its final event, so a gateway that buffers the entire stream cannot pass. The callback gets the service credential and the account selected by the gateway, and checks record ownership. Both clients supply the same legacy identity hint and `session` value. Readback checks the exact user-message sequence and user identity as well as each quota (`86`, `72`, from a starting balance of `100`). The post-restart readbacks add no model or callback calls. Development entry-point, existing memory gateway, direct callback, and client lifecycle replays also passed (`tests/smoke_import.py`, `tests/application_gateway.py`, `tests/application_callback.py`, `tests/client_release.py`).

## Independent check

A second operator reran the offline command and obtained the same results. Linux listener inspection of both lmlayer processes showed only the Unix socket, and both PostgreSQL processes listened only on loopback. After teardown all four sampled PIDs had exited and no new run-owned temporary directories remained.

## Still unverified

This host had no usable Docker, Podman or comparable container engine. YAML was parsed and the absence of published ports, PostgreSQL 18 volume target and DB health dependency were checked statically; this is not a container test. A future Engine run must build the image, exercise first-boot health and volume readback after `down`/`up`, confirm network reachability and no backend port publication, and replay SSE through actual ingress. Neither replay proves a production identity provider, live model/callback integrations, production TLS, or multi-worker hard budget enforcement.
