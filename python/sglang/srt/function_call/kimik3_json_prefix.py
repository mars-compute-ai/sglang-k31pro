"""Incremental check that streamed text is still a prefix of one valid JSON value (RFC 8259).

The Kimi K3 detector uses it to stream object and array tool arguments as the model writes them:
only text that some continuation could still turn into valid JSON goes out.
"""

_WHITESPACE = " \t\n\r"
_DIGITS = "0123456789"
_HEX = "0123456789abcdefABCDEF"
_ESCAPES = '"\\/bfnrt'
_LITERALS = ("true", "false", "null")

# Lexical states.
_VALUE = "value"  # a value must start here
_AFTER_VALUE = "after_value"  # a value just ended
_KEY_OR_CLOSE = "key_or_close"  # right after "{"
_KEY = "key"  # after "," in an object
_COLON = "colon"  # after an object key
_VALUE_OR_CLOSE = "value_or_close"  # right after "["
_STRING = "string"
_ESCAPE = "escape"
_UNICODE = "unicode"
_NUMBER = "number"
_LITERAL = "literal"
_DONE = "done"


class JsonPrefixScanner:
    """Feeds text one character at a time; stops at the first character no valid JSON could continue with.

    accepted counts the characters of the fed text that are still a valid JSON prefix. After a rejection
    it never grows again.
    """

    def __init__(self) -> None:
        self.accepted = 0
        self.rejected = False
        self._state = _VALUE
        self._stack: list[str] = []  # "{" or "["
        self._string_is_key = False
        self._unicode_left = 0
        self._number = ""  # the number so far, for its grammar
        self._literal = ""  # the literal so far

    def feed(self, text: str) -> int:
        """Scans text after what was fed before; returns how many of its characters were accepted."""
        start = self.accepted
        for char in text:
            if self.rejected or not self._step(char):
                self.rejected = True
                break
            self.accepted += 1
        return self.accepted - start

    def _step(self, char: str) -> bool:
        state = self._state
        if state == _STRING:
            return self._string_char(char)
        if state == _ESCAPE:
            if char == "u":
                self._state, self._unicode_left = _UNICODE, 4
                return True
            if char in _ESCAPES:
                self._state = _STRING
                return True
            return False
        if state == _UNICODE:
            if char not in _HEX:
                return False
            self._unicode_left -= 1
            if self._unicode_left == 0:
                self._state = _STRING
            return True
        if state == _NUMBER:
            if self._number_char(char):
                return True
            if not _number_complete(self._number):
                return False
            self._end_value()
            return self._step(char)
        if state == _LITERAL:
            candidate = self._literal + char
            if any(literal.startswith(candidate) for literal in _LITERALS):
                self._literal = candidate
                if candidate in _LITERALS:
                    self._end_value()
                return True
            return False
        if char in _WHITESPACE:
            return True
        if state in (_VALUE, _VALUE_OR_CLOSE):
            if state == _VALUE_OR_CLOSE and char == "]":
                return self._close("[")
            return self._start_value(char)
        if state in (_KEY_OR_CLOSE, _KEY):
            if state == _KEY_OR_CLOSE and char == "}":
                return self._close("{")
            if char != '"':
                return False
            self._state, self._string_is_key = _STRING, True
            return True
        if state == _COLON:
            if char != ":":
                return False
            self._state = _VALUE
            return True
        if state == _AFTER_VALUE:
            if not self._stack:
                return False
            if char == ",":
                self._state = _KEY if self._stack[-1] == "{" else _VALUE
                return True
            if char == "}":
                return self._close("{")
            if char == "]":
                return self._close("[")
            return False
        return False  # _DONE: only whitespace may follow the value

    def _string_char(self, char: str) -> bool:
        if char == '"':
            if self._string_is_key:
                self._string_is_key = False
                self._state = _COLON
            else:
                self._end_value()
            return True
        if char == "\\":
            self._state = _ESCAPE
            return True
        return ord(char) >= 0x20  # JSON strings take no raw control characters

    def _start_value(self, char: str) -> bool:
        if char == "{":
            self._stack.append("{")
            self._state = _KEY_OR_CLOSE
        elif char == "[":
            self._stack.append("[")
            self._state = _VALUE_OR_CLOSE
        elif char == '"':
            self._state, self._string_is_key = _STRING, False
        elif char == "-" or char in _DIGITS:
            self._state, self._number = _NUMBER, char
        elif any(literal.startswith(char) for literal in _LITERALS):
            self._state, self._literal = _LITERAL, char
        else:
            return False
        return True

    def _number_char(self, char: str) -> bool:
        candidate = self._number + char
        if not _number_prefix(candidate):
            return False
        self._number = candidate
        return True

    def _close(self, opener: str) -> bool:
        if not self._stack or self._stack[-1] != opener:
            return False
        self._stack.pop()
        self._end_value()
        return True

    def _end_value(self) -> None:
        self._number = self._literal = ""
        self._state = _AFTER_VALUE if self._stack else _DONE


def _number_prefix(text: str) -> bool:
    """Whether text can still grow into a JSON number."""
    i, n = 0, len(text)
    if i < n and text[i] == "-":
        i += 1
    if i == n:
        return True
    if text[i] == "0":
        i += 1
    elif text[i] in _DIGITS:
        while i < n and text[i] in _DIGITS:
            i += 1
    else:
        return False
    if i < n and text[i] == ".":
        i += 1
        if i == n:
            return True
        if text[i] not in _DIGITS:
            return False
        while i < n and text[i] in _DIGITS:
            i += 1
    if i < n and text[i] in "eE":
        i += 1
        if i < n and text[i] in "+-":
            i += 1
        if i == n:
            return True
        if text[i] not in _DIGITS:
            return False
        while i < n and text[i] in _DIGITS:
            i += 1
    return i == n


def _number_complete(text: str) -> bool:
    """Whether text is a whole JSON number (it ends in a digit)."""
    return _number_prefix(text) and text[-1:] in tuple(_DIGITS)
