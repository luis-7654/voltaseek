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
            return config - moving, moving
    except (OSError, sqlite3.Error):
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
                return {i for i, bit in enumerate(found[0]) if bit == '1'}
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
            return moving
    except (OSError, sqlite3.Error):
        return default
