# Authenticated application gateway — loopback replay

Verified against the public release [`0ba453985e7c76f0bf2d46786e7ef50299fd71b0`](https://github.com/ZisIsNotZis/lmlayer/tree/0ba453985e7c76f0bf2d46786e7ef50299fd71b0) with only `tests/application_gateway.py` added to a clean release archive. No product code changes. The same check passed in the local worktree. An independent teammate unpacked the archive separately, byte-compared all 37 archive files with the fetched release, added the same fixture alone and reproduced both `PASS` lines with exit 0.

From the checkout containing the fixture, with Python 3.11+, repository requirements and the OpenAI Python SDK installed:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/application_gateway.py
```

For an exact-release replay, unpack the release tarball into a fresh scratch directory, copy `tests/application_gateway.py` into its `tests/` directory, and run the same command from that export. Release tarball SHA-256: `5c406f022aca5fe124b3bef309faa366584ab636bdd0f12e3d3f02aa00a5d5fa`. Fixture SHA-256: `330fbdd6c142366f0dabba708845f7554b6b75bfc809b72dba822ecb232ae6e0`.

## What the replay proves

The SDK reaches a loopback HTTP gateway. The gateway maps two valid fixture bearer tokens to different users and discards the clients' shared legacy `x-user-id` hint. The gateway forwards only chat and usage to lmlayer, using a Unix socket (`0600` inside a private temporary directory) rather than a TCP listener. The socket lives on a local filesystem under `/tmp` so the replay also works when the checkout is on a mounted filesystem that cannot bind a Unix socket. The callback and model use separate loopback listeners. Command execution and search are disabled.

| Check | Observed |
| --- | --- |
| Order lookup | Alice's named JSON lookup returned `ready`; Bob's required SSE lookup returned `shipped`. Bob's normal lookup of Alice's reference returned only `unavailable`. The callback checked the layer bearer token and used `x-lmlayer-user` to scope the order. |
| JSON and SSE continuation | Exactly one callback and two model requests per turn. The continuation switched to `auto`. In SSE, the client received answer text before the fake model was allowed to finish, then received one successful stop with complete text. |
| History and quota | Both callers used `session: "orders"`. Each saw only their own turns. Starting from 100 each, Alice ended at 86 and Bob at 72 (14 tokens per lookup turn); history and usage reads called neither model nor callback. |

**Buffering control:** In a scratch copy of the fixture, replacing the gateway's incremental relay with `await rsp.aread()` prevented the SDK from seeing answer text before upstream completion. The wait expired and the stream failed. A real gateway should relay SSE without waiting for the full body; the shipped replay checks this without relying on comparing clock timings.

**Scope:** This is one private application with two authenticated accounts, one callback, in-memory state, and ordinary synthetic traffic on POSIX. It is not a reusable production authentication gateway. It does not verify a real identity provider, TLS, container or ingress networking, separate OS service users, or a production order store. The socket sees the gateway's verified identity; other processes authorized to use that socket would have the same trust. Keep the listener private and enforce authorization in the actual callback. Corpus permissions, multi-tenant isolation and multi-worker hard budget caps are outside this result. Existing disconnect, retrieval, logging and PostgreSQL restart evidence was not rerun for this check.

The recorded fixture digest refers to the [published gateway fixture](https://github.com/ZisIsNotZis/lmlayer/blob/973304c795986e171c2fe409eb55eddd85e53b16/tests/application_gateway.py). The current fixture shares its gateway and readback helpers with the [private deployment replay](private-deployment.md).
