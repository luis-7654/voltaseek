"""Learn variable system metadata in the inference server, before tokenization.

A sample is a sequence of paragraph fingerprints. A field's position, shape
and surrounding stable paragraphs identify it, independently of client name.
Only hashes and layout decisions go into SQLite. Actual hits still require the
model's exact token comparison. No user/assistant text is used as training data.
"""
import hashlib
import os
import re
import sqlite3
from contextlib import closing

# Move whole metadata blocks only. Never extract a changed word from prose.
_PAIR = re.compile(r"([-* ]*[\w. -]{1,64}[:=]\s*)([\w./@+:-]{1,256})")
_TAG = re.compile(r"<([\w.-]+)>([^<>\n]{1,512})</\1>")
# Opaque changing components can also appear without a conventional field:
# "Instance [abc-12345]", "run 7f4e3a9c", "workspace /srv/foo".
_OPAQUE = re.compile(r"(?<!\w)(?:/[\w./-]+|(?=[\w.-]*\d)[\w.-]{5,})(?!\w)")


def digest(value):
    return hashlib.sha256(value.encode()).digest()


# MAYA_DS4_PREFIX_PIN_CACHE=1 (w5kv; the environment's value, else DS4_LIVE_TUNE's): the layouts pinned per initial prompt
# are also kept in this process.  fields.db is opened with a 0.25 s lock timeout; a request that found it busy (another
# request's BEGIN IMMEDIATE, two conversations at once) used the default layout instead of its pinned one, so that one
# request rendered its system text differently and read the whole conversation again (a fork-like full re-read
# mid-conversation).  With the cache a pin seen once in this process is used whatever the database says then; the
# database stays the store across restarts.  Off: as before.
_PINS = {}
_PINS_MAX = 4096
_PIN_ERRORS = {"n": 0}


def _pin_cache_on():
    v = os.environ.get("MAYA_DS4_PREFIX_PIN_CACHE")
    if v is None:
        try:
            from serve.frontend import _live_tune_value
            v = _live_tune_value("MAYA_DS4_PREFIX_PIN_CACHE")
        except Exception:
            v = None
    return (v or "0") not in ("", "0")


def _pin_put(kind, pin, value):
    if len(_PINS) >= _PINS_MAX:
        _PINS.pop(next(iter(_PINS)))
    _PINS[(kind, pin)] = value


def _pin_error(where, e):
    _PIN_ERRORS["n"] += 1
    n = _PIN_ERRORS["n"]
    if n <= 5 or n % 100 == 0:
        print(f"[maya] prefix learning: fields.db not used for {where} ({type(e).__name__}: {e}); {n} so far"
              f"{' - layout from this process' if _pin_cache_on() else ''}", flush=True)


def shape_of(p):
    if len(p) > 4096:
        return None
    tags = []
    for line in p.split('\n'):
        if (m := _PAIR.fullmatch(line)):
            tags.append(('field', m[1]))
        elif (m := _TAG.fullmatch(line)):
            tags.append(('tag', m[1]))
        elif len(line) <= 128 and len(line.split()) <= 5 and _OPAQUE.search(line):
            tags.append(('opaque', _OPAQUE.sub('#', line)))
        else:
            return None
    return tags


def classify(paragraphs, first_user, learn):
    """Return config and session indices. Pin the layout per initial prompt.
    Unseen fields already follow the common core, so a second user can hit it
    even before we have enough observations to recognize a volatile field.
    """
    fields = {}
    fenced = False
    for i, paragraph in enumerate(paragraphs):
        fences = paragraph.count("```") + paragraph.count("~~~")
        if fences:
            fenced ^= bool(fences % 2)
        elif not fenced and (shape := shape_of(paragraph)):
            fields[i] = shape
    if not fields or len(fields) > 128:
        return set(), set()
    config = set(fields)
    root = os.environ.get("MAYA_DS4_PREFIX_LEARNING_DIR", os.environ.get("DS4_PREFIX_LEARNING_DIR"))
    if not root:
        return config, set()
    shape = digest(repr([('key', fields[i]) if i in fields else ('text', p)
                         for i, p in enumerate(paragraphs)]))
    pin = digest(repr((shape, paragraphs, first_user)))
    cache = _pin_cache_on()
    if cache and ('fields', pin) in _PINS:
        moving = _PINS[('fields', pin)]
        return config - moving, set(moving)
    try:
        os.makedirs(root, mode=0o700, exist_ok=True)
        if os.stat(root).st_mode & 0o077:
            return config, set()
        with closing(sqlite3.connect(os.path.join(root, 'fields.db'), timeout=0.25)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS fields(k BLOB UNIQUE,v BLOB,changing INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS pins(k BLOB UNIQUE,mask TEXT)")
            found = db.execute("SELECT mask FROM pins WHERE k=?", (pin,)).fetchone()
            if found:
                moving = {i for i, bit in zip(fields, found[0]) if bit == '1'}
                if cache:
                    _pin_put('fields', pin, frozenset(moving))
                return config - moving, moving
            if not learn:
                return config, set()
            moving = set()
            for i in fields:
                key = digest(shape.hex() + ':' + str(i))
                db.execute("INSERT INTO fields VALUES(?,?,0) ON CONFLICT(k) DO UPDATE SET "
                           "changing=changing OR v<>excluded.v", (key, digest(paragraphs[i])))
                if db.execute("SELECT changing FROM fields WHERE k=?", (key,)).fetchone()[0]:
                    moving.add(i)
            db.execute("INSERT INTO pins VALUES(?,?)", (pin, ''.join('01'[i in moving] for i in fields)))
            for table in ('pins', 'fields'):
                db.execute(f"DELETE FROM {table} WHERE rowid <= (SELECT max(rowid) FROM {table})-16384")
            if cache:
                _pin_put('fields', pin, frozenset(moving))
            return config - moving, moving
    except (OSError, sqlite3.Error) as e:
        _pin_error("a system prompt's layout", e)
        return config, set()


def reminder_layout(texts, session, first_user, learn):
    """Learn which leading user-role blocks vary, without storing their text.

    An isolated timestamp in a document is weak evidence. Give the first
    occurrence a checkpoint immediately. Learn changes only within the same
    surrounding template. A repeated exact variant keeps its established
    layout, and all cache hits still compare the complete token sequence.
    """
    default = set(session)
    root = os.environ.get("MAYA_DS4_PREFIX_LEARNING_DIR", os.environ.get("DS4_PREFIX_LEARNING_DIR"))
    if not root or not texts or len(texts) > 64:
        return default
    # Anchor on the field label or the opening of a document, not on its
    # value. Independent documents with the same label can remain reusable.
    def anchor(text):
        body = text.removeprefix('<system-reminder>').strip()
        head = re.split(r'[:=\n]', body, maxsplit=1)[0][:96]
        return digest(head).hex()
    shape = digest(repr([anchor(t) for t in texts]))
    values = [digest(t) for t in texts]
    pin = digest(repr((shape, values, first_user)))
    cache = _pin_cache_on()
    if cache and ('reminders', pin) in _PINS:
        return set(_PINS[('reminders', pin)])
    try:
        os.makedirs(root, mode=0o700, exist_ok=True)
        if os.stat(root).st_mode & 0o077:
            return default
        with closing(sqlite3.connect(os.path.join(root, 'fields.db'), timeout=0.25)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS reminder_values(k BLOB UNIQUE,v BLOB)")
            db.execute("CREATE TABLE IF NOT EXISTS reminder_pins(k BLOB UNIQUE,mask TEXT)")
            found = db.execute("SELECT mask FROM reminder_pins WHERE k=?", (pin,)).fetchone()
            if found:
                got = {i for i, bit in enumerate(found[0]) if bit == '1'}
                if cache:
                    _pin_put('reminders', pin, frozenset(got))
                return got
            if not learn:
                return default
            moving = set(default)
            for i, value in enumerate(values):
                if i in session:
                    continue
                key = digest(shape.hex() + ':' + str(i))
                row = db.execute("SELECT v FROM reminder_values WHERE k=?", (key,)).fetchone()
                if row and row[0] != value:
                    moving.add(i)
                # Repeated identical documents become eligible again after
                # edits. A changing value always travels with this request.
                db.execute("INSERT OR REPLACE INTO reminder_values VALUES(?,?)",
                           (key, value))
            db.execute("INSERT INTO reminder_pins VALUES(?,?)",
                       (pin, ''.join('01'[i in moving] for i in range(len(texts)))))
            for table in ('reminder_pins', 'reminder_values'):
                db.execute(f"DELETE FROM {table} WHERE rowid <= (SELECT max(rowid) FROM {table})-16384")
            if cache:
                _pin_put('reminders', pin, frozenset(moving))
            return moving
    except (OSError, sqlite3.Error) as e:
        _pin_error("the leading reminders' layout", e)
        return default
