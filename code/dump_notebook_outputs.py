"""Scan notebooks: extract text outputs, count per-image name mentions, list saved files."""
import json, sys, os, re, glob

root = sys.argv[1]
out_dir = sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
pat = re.compile(r"(benign|malignant) \(\d+\)")
rows = []
for nb in sorted(glob.glob(os.path.join(root, "**", "*.ipynb"), recursive=True)):
    try:
        d = json.load(open(nb, encoding="utf-8"))
    except Exception as e:
        rows.append((nb, "ERR", str(e)))
        continue
    texts = []
    for c in d.get("cells", []):
        for o in c.get("outputs", []) or []:
            if o.get("output_type") == "stream":
                t = o.get("text", "")
                texts.append(t if isinstance(t, str) else "".join(t))
            elif o.get("output_type") in ("execute_result", "display_data"):
                dd = o.get("data", {})
                if "text/plain" in dd:
                    t = dd["text/plain"]
                    texts.append(t if isinstance(t, str) else "".join(t))
    full = "\n".join(texts)
    names = set(m.group(0) for m in pat.finditer(full))
    base = os.path.basename(nb)
    with open(os.path.join(out_dir, base + ".txt"), "w", encoding="utf-8") as f:
        f.write(full)
    rows.append((os.path.relpath(nb, root), len(full), len(names)))
for r in rows:
    print(r)
