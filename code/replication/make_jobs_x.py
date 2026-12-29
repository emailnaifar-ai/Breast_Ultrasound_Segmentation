"""Block E: jobs for one core type = block A runs whose log shows that they were trained by the worker of the other core type."""
import json, re, sys
D, log, out = sys.argv[1:]
raw = open(log, "rb").read(); txt = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", "replace")
seen = set(re.findall(r"^(r18_article_s\d+) ep ", txt, re.M))
J = [dict(j, tag=j["tag"] + "_x") for j in json.load(open(D + r"\jobs.json")) if j["tag"] in seen]
json.dump(J, open(out, "w"), indent=1); print(len(J), "jobs", [j["tag"] for j in J])
