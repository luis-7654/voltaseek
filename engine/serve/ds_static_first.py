"""TLLX: static start first (MAYA_DS4_STATIC_FIRST=1) - a new conversation of a known harness reads only its own part.

Harnesses put per-session text (working directory, date, git status, memory paths) into their system prompt and into
system messages they send next to the first user message, before or after the long static part (instructions, tool
schemas).  The DeepSeek engine keeps a prompt's state at one shared point (the end of the system prompt and its tools)
and gives it to every conversation whose prompt begins with the same tokens, so one changed path near the start made
every new conversation read its whole start again (Claude Code: 13.7k tokens, 12.8 s before the first token).

Here the system text a request sends before its first answer is cut into paragraphs.  Paragraphs with per-session
content go, in their order, into one system message right after the leading one; everything else stays in the leading
system message, which the tools follow.  The engine's shared point then sits at the start of that second message
(server.deepseek_restore_points), so every conversation of the same harness, version and configuration shares the
whole static start, and only the session paragraphs, the effort line and the user's message are read.

With MAYA_DS4_PREFIX_TIERS the core, installation and reminder boundaries are kept separately.
The rewrite only depends on the messages before the first assistant turn, so every later turn of the same
conversation renders the same start again (its own kept state stays valid).  Nothing is removed or reworded: the
same paragraphs reach the model, the session paragraphs a little later than the harness placed them."""
import re

# per-session content: the session's working directory (where the harness names it, and inside other paths: Claude
# Code's memory folder spells it with dashes), dates and times, git state.  A paragraph that holds one goes behind the
# shared point; a static paragraph caught by accident is only read again with the session part.  Other absolute paths
# (a harness's install, its skills) stay: they are the same in every session of that installation.
_DATE = re.compile("|".join([
    r"\b(?:19|20)\d\d-[01]\d-[0-3]\d\b",
    r"\b(?:19|20)\d\d/[01]\d/[0-3]\d\b",
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*,? (?:\d{1,2} )?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b",
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? (?:19|20)\d\d\b",
    r"\b\d{1,2}:\d\d(?::\d\d)?\s*(?:UTC|[AP]M|[+-]\d\d:?\d\d)\b",
    r"(?i:\btoday'?s date\b|\bcurrent (?:date|time)\b)",
    r"(?i:\bgitStatus\b|\bgit status at the start\b|\bcurrent branch:|\brecent commits:|\bis (?:directory )?a git repo(?:sitory)?:)",
]))
_CWD = re.compile(r"(?i)(?:working directory|workspace root folder|<cwd>|\bcwd\b)\s*[:=]?\s*`?([^\s`<]+)")


def session_dirs(texts) -> set:
    """The working directories the texts name (and Claude Code's dashed spelling of them)."""
    out = set()
    for t in texts:
        for m in _CWD.finditer(t or ""):
            d = m.group(1).rstrip(".,;)")
            if len(d) > 1 and (d.startswith("/") or re.match(r"[A-Za-z]:\\", d)):
                out.add(d)
                out.add(re.sub(r"[^A-Za-z0-9]", "-", d))
    return out


def is_dynamic(paragraph: str, dirs=()) -> bool:
    return bool(_DATE.search(paragraph)) or any(d in paragraph for d in dirs)


def _text(content):
    """A system message's text (a string, or its text parts joined as the template joins them), None for other
    content (pictures): such a message is left where it is."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if not isinstance(p, dict) or p.get("type") not in ("text", "input_text", None) or "text" not in p:
                return None
            out.append(p.get("text") or "")
        return "".join(out)
    return None


def _paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n{2,}", text) if p.strip()]


def static_first(history: list[dict]) -> tuple[list[dict], bool]:
    """(messages with the static start first, whether a session message stands at index 1).  history is the
    template's message list (a copy the caller may change).  A leading system message always gets the session
    message after it, empty when nothing is per-session: the effort line goes there (the console writes its own level
    per account and request), so the shared start never depends on the effort."""
    if not history or history[0].get("role") != "system":
        return history, False
    first_assistant = next((i for i, m in enumerate(history) if m.get("role") == "assistant"), len(history))
    # the system messages before the first answer (the leading one and the ones a harness sends beside the first
    # user message), in order; a message whose content is not plain text stays where it is
    picked = [0] + [i for i in range(1, first_assistant)
                    if history[i].get("role") == "system" and not history[i].get("tools") and _text(history[i].get("content")) is not None]
    texts = [_text(history[i].get("content")) for i in picked]
    if texts[0] is None:
        return history, False
    dirs = session_dirs(texts)
    static, dynamic = [], []
    core_end = 0
    for index, t in enumerate(texts):
        for p in _paragraphs(t):
            if not is_dynamic(p, dirs):
                static.append(p)
                continue
            # a list with a per-session line (Claude Code's environment: working directory, git, platform, shell):
            # only those lines go behind the shared point, the rest of the list stays in the static start
            lines = p.split("\n")
            moving = [ln for ln in lines if is_dynamic(ln, dirs)]
            staying = [ln for ln in lines if not is_dynamic(ln, dirs)]
            if len(lines) >= 3 and moving and sum(len(x) for x in staying) > sum(len(x) for x in moving):
                static.append("\n".join(staying))
                dynamic.append("\n".join(moving))
            else:
                dynamic.append(p)
        if index == 0:
            core_end = len(static)
    from serve.frontend import _live_flag
    tiered = _live_flag("MAYA_DS4_PREFIX_TIERS")
    user_at = next((i for i in range(1, first_assistant) if history[i].get("role") == "user"), None)
    config, reminders, new_user = [], [], None
    if tiered and user_at is not None:
        from serve.ds_prefix_learning import classify
        fields, moving = classify(static, history[user_at], first_assistant == len(history))
        # Secondary system messages (hooks/skills) belong to the installation.
        # The core is independent of them, even on the first observation.
        fields.update(set(range(core_end, len(static))) - moving)
        config = [p for i, p in enumerate(static) if i in fields]
        dynamic.extend(p for i, p in enumerate(static) if i in moving)
        static = [p for i, p in enumerate(static) if i not in fields | moving]
        # Partition leading reminder blocks without promoting user text.
        if user_at == 1:
            new_user, reminders = _split_reminders(history[user_at], dirs, first_assistant == len(history))

    moved = dynamic or len(picked) > 1 or config
    lead = dict(history[0], content="\n\n".join(static)) if moved else history[0]
    out = [lead]
    if tiered:
        out.append({"role": "system", "content": "\n\n".join(config)})
    if reminders:
        out.append({"role": "user", "content": "\n\n".join(reminders)})
    out.append({"role": "system", "content": "\n\n".join(dynamic), "_session": True})
    drop = set(picked)
    out += [new_user if (i == user_at and new_user is not None) else m for i, m in enumerate(history) if i not in drop]
    return out, True


_REMINDER = re.compile(r"\s*(<system-reminder>.*?</system-reminder>)", re.S)


_SESSION_LABEL = re.compile(
    r"(?i)^\s*(?:gitStatus\b|git status at the start|current branch:|recent commits:|"
    r"today'?s date\b|current (?:date|time)\b|working directory\b|cwd\b)")


def _split_reminders(msg: dict, dirs, learn=True):
    """Keep reminder blocks in the user role, with the actual question last."""
    from serve.ds_prefix_learning import reminder_layout
    key = "content_blocks" if isinstance(msg.get("content_blocks"), list) else "content"
    content = msg.get(key)
    texts = []
    if isinstance(content, str):
        pos = 0
        while (match := _REMINDER.match(content, pos)):
            texts.append(match.group(1))
            pos = match.end()
        rest = content[pos:].lstrip("\n")
        if not rest.strip():
            return None, []
    elif isinstance(content, list):
        for part in content:
            if not (isinstance(part, dict) and part.get("type") in ("text", "input_text")
                    and isinstance(part.get("text"), str)):
                break
            text = part["text"].strip()
            if not _REMINDER.fullmatch(text):
                break
            texts.append(text)
        if len(texts) == len(content):
            return None, []
    else:
        return None, []
    if not texts:
        return None, []
    session = set()
    for i, text in enumerate(texts):
        body = text.removeprefix("<system-reminder>").removesuffix("</system-reminder>").strip()
        # Some clients prepend a short explanatory sentence before gitStatus.
        if (_SESSION_LABEL.match(body) or re.search(r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?gitStatus[ \t]*(?::|$)", body[:256])
                or (len(body) < 512 and is_dynamic(body, dirs))):
            session.add(i)
    moving = reminder_layout(texts, session, msg, learn)
    blocks = [t for i, t in enumerate(texts) if i not in moving]
    if not blocks:
        return None, []
    if isinstance(content, str):
        tail = "\n\n".join([t for i, t in enumerate(texts) if i in moving] + [rest])
    else:
        tail = [part for i, part in enumerate(content) if i >= len(texts) or i in moving]
    return dict(msg, **{key: tail}), blocks
