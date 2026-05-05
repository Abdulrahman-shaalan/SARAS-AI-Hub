from pathlib import Path

path = Path("static/js/app.js")
text = path.read_text(encoding="utf-8")

pairs = {
    "{": "}",
    "(": ")",
    "[": "]",
}

stack = []
line = 1
col = 0
in_string = None
escape = False
in_line_comment = False
in_block_comment = False

for i, ch in enumerate(text):
    col += 1

    if ch == "\n":
        line += 1
        col = 0
        in_line_comment = False
        continue

    nxt = text[i + 1] if i + 1 < len(text) else ""

    if in_line_comment:
        continue

    if in_block_comment:
        if ch == "*" and nxt == "/":
            in_block_comment = False
        continue

    if in_string:
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == in_string:
            in_string = None
        continue

    if ch == "/" and nxt == "/":
        in_line_comment = True
        continue

    if ch == "/" and nxt == "*":
        in_block_comment = True
        continue

    if ch in ("'", '"', "`"):
        in_string = ch
        continue

    if ch in pairs:
        stack.append((ch, line, col))
        continue

    if ch in pairs.values():
        if not stack:
            print(f"ERROR: extra closing {ch} at line {line}, col {col}")
            raise SystemExit(1)

        opening, opening_line, opening_col = stack.pop()
        if pairs[opening] != ch:
            print(
                f"ERROR: mismatch {opening} at line {opening_line}, col {opening_col} "
                f"closed by {ch} at line {line}, col {col}"
            )
            raise SystemExit(1)

if in_string:
    print(f"ERROR: unclosed string {in_string}")
    raise SystemExit(1)

if in_block_comment:
    print("ERROR: unclosed block comment")
    raise SystemExit(1)

if stack:
    opening, opening_line, opening_col = stack[-1]
    print(f"ERROR: unclosed {opening} from line {opening_line}, col {opening_col}")
    raise SystemExit(1)

print("OK: basic bracket/string check passed.")
