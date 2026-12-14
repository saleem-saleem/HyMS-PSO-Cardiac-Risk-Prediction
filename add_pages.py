"""Add page numbers of the revised manuscript to every change block of response.json."""
import json, re, subprocess, sys
pdf = sys.argv[1]
n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
norm = lambda s: re.sub(r"[\s\-‐–—’'“”\"]+", "", s).lower()
pages = [norm(subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), pdf, "-"], capture_output=True, text=True).stdout) for i in range(1, n + 1)]
B = json.load(open("/home/claude/rev/response.json"))
miss = []
for b in B:
    if b.get("t") == "change" and b.get("key"):
        k = norm(b["key"])
        hit = [i + 1 for i, t in enumerate(pages) if k in t]
        if not hit and len(k) > 25:
            hit = [i + 1 for i, t in enumerate(pages) if k[:25] in t]
        if hit:
            b["page"] = str(hit[0]) if len(hit) == 1 else f"{hit[0]}" if hit[-1] - hit[0] > 3 else f"{hit[0]}–{hit[-1]}" if hit[-1] != hit[0] else str(hit[0])
        else:
            miss.append(b["key"])
json.dump(B, open("/home/claude/rev/response.json", "w"), ensure_ascii=False, indent=0)
print("pages:", n, "missing keys:", miss)
