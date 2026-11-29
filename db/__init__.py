"""Database backend selection helper.

With `DB` set, the Postgres/pgvector backend is used; otherwise the in-memory
NumPy backend is used, which is the documented development default. The choice
is made before importing either module, because `db/pg.py` builds its engine
from `DB` at import time — so an unset `DB` silently fell back to local storage
through a caught `KeyError`, printing a traceback on every start.
"""

from os import environ

if environ.get('DB'):
    from .pg import *
else:
    from .local import *
