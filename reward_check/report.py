"""Plain-text table for the terminal."""
from .check import number

COLOURS = {"red": "31", "yellow": "33", "green": "32", "bold": "1"}


def paint(text, colour, enabled):
    return f"\033[{COLOURS[colour]}m{text}\033[0m" if enabled else text


def _short(name, width=28):
    return name if len(name) <= width else name[:width - 3] + "..."


def _top_terms(terms, n=3):
    def size(item):
        return abs(item[1]) if isinstance(item[1], float) else float("inf")
    shown = sorted((i for i in terms.items() if size(i) >= 0.005), key=size, reverse=True)[:n]
    return "  ".join(f"{_short(k)} {number(v, '+') if isinstance(v, float) else v}"
                     for k, v in shown)


def format_report(report, colour=False):
    width = max(len(r["pose"]) for r in report["rows"])
    header = f"{'pose':<{width}}  {'role':<4}  {'total':>7}  top terms"
    lines = [f"stage: {report['stage']}", "", paint(header, "bold", colour), "-" * len(header)]
    for row in report["rows"]:
        total = "--" if row["total"] is None else number(row["total"])
        lines.append(f"{row['pose']:<{width}}  {row['role']:<4}  {total:>7}  "
                     f"{row['error'] and 'error' or _top_terms(row['terms'])}".rstrip())
    lines += ["", paint("FLAGS", "bold", colour)]
    for f in report["flags"]:
        lines.append("  " + paint(f["message"], f["level"], colour))
    for row in report["rows"]:
        lines += [f"  POSE PROBLEM: {row['pose']}: {p}" for p in row["problems"]]
    if report["passed"]:
        lines.append("  " + paint("No red flags: every expected ordering holds.", "green", colour))
    return "\n".join(lines)
