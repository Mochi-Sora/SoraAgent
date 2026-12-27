"""Identity drift monitoring and streaming edit extraction."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import ClassVar

from .config import (
    _KIND_LIMITS,
    _SENTINEL_RE,
    _SOUL_EDIT_CLOSE_RE,
    _SOUL_EDIT_OPEN_RE,
    _SOUL_EDIT_RE,
    _USER_EDIT_CLOSE_RE,
    _USER_EDIT_OPEN_RE,
    _USER_EDIT_RE,
    ExtractedIdentityEdits,
    IdentityIssue,
    IdentityValidation,
    _has_control_chars,
    _parse_bullets,
    canonicalize,
)


class IdentityMonitor:
    """Pure, deterministic validation for one identity document."""

    def __init__(self, document: str) -> None:
        if document not in _KIND_LIMITS:
            raise ValueError("document must be 'user' or 'soul'")
        self.document = document
        self.limit = _KIND_LIMITS[document]

    def validate(
        self, candidate: str, previous: str | None = None
    ) -> IdentityValidation:
        if not isinstance(candidate, str):
            issue = IdentityIssue(
                "E_TYPE", "Identity document must be text.", self.document
            )
            return IdentityValidation(False, False, 0, (issue,))

        text = canonicalize(candidate)
        issues: list[IdentityIssue] = []
        warnings: list[str] = []

        if _has_control_chars(text):
            issues.append(
                IdentityIssue(
                    "E_CHARS",
                    "Identity document contains a control or invisible character.",
                    self.document,
                )
            )
        if _SENTINEL_RE.search(text):
            issues.append(
                IdentityIssue(
                    "E_SENTINEL",
                    "Identity document must not contain reserved edit markers.",
                    self.document,
                )
            )

        bullets, bullet_issues = _parse_bullets(text, self.document)
        issues.extend(bullet_issues)

        chars = len(text)
        if chars > self.limit:
            issues.append(
                IdentityIssue(
                    "E_TOO_LONG",
                    f"{self.document.upper()}.md is {chars} characters; the limit is "
                    f"{self.limit}.",
                    self.document,
                )
            )
        if chars >= int(self.limit * 0.9):
            warnings.append(
                f"{self.document.upper()}.md is using {chars} of {self.limit} characters."
            )

        unchanged = (
            not issues
            and isinstance(previous, str)
            and canonicalize(previous) == text
        )

        return IdentityValidation(
            ok=not issues,
            unchanged=unchanged,
            chars=chars,
            issues=tuple(issues),
            warnings=tuple(warnings),
            text=text,
            bullets=tuple(bullets),
        )


def _collapse_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    blank = False
    for line in text.split("\n"):
        line = line.rstrip()
        if not line:
            if blank:
                continue
            blank = True
        else:
            blank = False
        out.append(line)
    return "\n".join(out).strip()


def _extract_block(
    response: str, tag: str
) -> tuple[str, str | None, list[IdentityIssue]]:
    document = tag
    full_re = _USER_EDIT_RE if tag == "user" else _SOUL_EDIT_RE
    open_re = _USER_EDIT_OPEN_RE if tag == "user" else _SOUL_EDIT_OPEN_RE
    close_re = _USER_EDIT_CLOSE_RE if tag == "user" else _SOUL_EDIT_CLOSE_RE

    opens = len(open_re.findall(response))
    closes = len(close_re.findall(response))
    matches = list(full_re.finditer(response))
    issues: list[IdentityIssue] = []
    edit: str | None = None

    if opens != closes:
        issues.append(
            IdentityIssue(
                "E_PROTOCOL",
                f"The <{tag}_edit> block is not closed.",
                document,
            )
        )
    if len(matches) > 1 or opens > 1:
        issues.append(
            IdentityIssue(
                "E_PROTOCOL",
                f"Only one <{tag}_edit> block is allowed.",
                document,
            )
        )
    if opens == 0 and closes:
        issues.append(
            IdentityIssue(
                "E_PROTOCOL",
                f"Unexpected closing </{tag}_edit> marker.",
                document,
            )
        )

    if len(matches) == 1 and opens == 1 and closes == 1:
        match = matches[0]
        edit = match.group(1).strip()
        response = response[: match.start()] + response[match.end() :]
        return response, edit, issues

    if not opens and not closes:
        return response, None, issues

    response = full_re.sub("", response)
    opening = open_re.search(response)
    if opening:
        response = response[: opening.start()]
    response = close_re.sub("", response)
    response = open_re.sub("", response)
    return response, None, issues


class StreamingEditFilter:
    """Remove identity-edit blocks from a live token stream.

    Providers stream the raw model text, but ``<user_edit>`` and
    ``<soul_edit>`` blocks are an internal instruction to the identity
    monitor.  Filtering them after the fact leaves the raw block on screen
    (and makes the cleaned final answer look like a second reply), so the
    deltas are filtered before they reach a channel.

    Visible text is emitted as soon as it is safe to do so.  Trailing
    whitespace is held until the next character or newline, and blank lines
    are collapsed the same way as :func:`_collapse_text`, so the streamed
    snapshot matches the final visible answer.
    """

    _OPEN_RE = re.compile(r"<(user_edit|soul_edit)\s*>", re.IGNORECASE)
    _CLOSE_RE: ClassVar[dict[str, re.Pattern[str]]] = {
        "user": re.compile(r"</user_edit\s*>", re.IGNORECASE),
        "soul": re.compile(r"</soul_edit\s*>", re.IGNORECASE),
    }
    _STRAY_CLOSE_RE = re.compile(
        r"</(?:user_edit|soul_edit)\s*>", re.IGNORECASE
    )
    _TAG_PREFIXES = (
        "<user_edit",
        "<soul_edit",
        "</user_edit",
        "</soul_edit",
    )

    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit = emit
        self._buffer = ""
        self._mode: str | None = None
        self._line = ""
        self._line_emitted = False
        self._started = False
        self._blank = False

    def feed(self, text: str) -> None:
        if not text:
            return
        self._buffer += text
        self._consume(final=False)

    def finish(self) -> None:
        self._consume(final=True)
        # Any remainder is trailing whitespace; _collapse_text drops it.
        self._line = ""
        self._line_emitted = False

    # -- block parsing -------------------------------------------------

    def _consume(self, *, final: bool) -> None:
        while True:
            if self._mode is not None:
                close = self._CLOSE_RE[self._mode].search(self._buffer)
                if close:
                    self._buffer = self._buffer[close.end() :]
                    self._mode = None
                    continue
                keep = self._partial_start(self._buffer, closing=True)
                self._buffer = self._buffer[keep:] if keep is not None else ""
                return

            open_tag = self._OPEN_RE.search(self._buffer)
            if open_tag:
                self._visible(self._buffer[: open_tag.start()])
                self._mode = "user" if open_tag.group(1).lower() == "user_edit" else "soul"
                self._buffer = self._buffer[open_tag.end() :]
                continue

            stray = self._STRAY_CLOSE_RE.search(self._buffer)
            if stray:
                self._visible(self._buffer[: stray.start()])
                self._buffer = self._buffer[stray.end() :]
                continue

            if final:
                cut = self._partial_start(self._buffer)
                if cut is None:
                    self._visible(self._buffer)
                elif cut:
                    self._visible(self._buffer[:cut])
                self._buffer = ""
                return

            cut = self._partial_start(self._buffer)
            if cut is None:
                self._visible(self._buffer)
                self._buffer = ""
            elif cut:
                self._visible(self._buffer[:cut])
                self._buffer = self._buffer[cut:]
            return

    def _partial_start(self, text: str, *, closing: bool = False) -> int | None:
        """Return the index where a split tag prefix begins, if any."""
        index = text.rfind("<")
        if index < 0:
            return None
        suffix = text[index:].lower()
        if closing:
            candidates = [
                prefix for prefix in self._TAG_PREFIXES if prefix.startswith("</")
            ]
        else:
            candidates = list(self._TAG_PREFIXES)
        if any(candidate.startswith(suffix) for candidate in candidates):
            return index
        if re.fullmatch(r"</?(?:user_edit|soul_edit)\s*", suffix):
            return index
        return None

    # -- visible text --------------------------------------------------

    def _visible(self, text: str) -> None:
        if not text:
            return
        self._line += text
        while "\n" in self._line:
            line, self._line = self._line.split("\n", 1)
            self._end_line(line)
        self._flush_partial()

    def _flush_partial(self) -> None:
        if not self._line:
            return
        cut = self._partial_start(self._line)
        safe = self._line if cut is None else self._line[:cut]
        emit_len = len(safe.rstrip(" \t"))
        if not emit_len:
            return
        self._emit(safe[:emit_len])
        self._line = self._line[emit_len:]
        self._line_emitted = True

    def _end_line(self, line: str) -> None:
        if self._line_emitted:
            rest = line.rstrip()
            if rest:
                self._emit(rest)
            self._emit("\n")
            self._line_emitted = False
            self._started = True
            self._blank = False
            return

        line = line.rstrip()
        if not line:
            if not self._started or self._blank:
                return
            self._blank = True
            self._emit("\n")
            return

        self._started = True
        self._blank = False
        self._emit(line + "\n")


def extract_identity_edits(response: str) -> ExtractedIdentityEdits:
    """Split a response into visible text and optional identity edit blocks."""
    if not isinstance(response, str):
        issue = IdentityIssue("E_TYPE", "Model response must be text.")
        return ExtractedIdentityEdits("", None, None, (issue,))

    text, user_edit, user_issues = _extract_block(response, "user")
    text, soul_edit, soul_issues = _extract_block(text, "soul")
    issues = tuple(user_issues + soul_issues)
    return ExtractedIdentityEdits(
        _collapse_text(text), user_edit, soul_edit, issues
    )
