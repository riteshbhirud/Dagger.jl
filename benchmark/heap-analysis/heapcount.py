import json, sys, collections
d = json.load(open(sys.argv[1])); meta = d["snapshot"]["meta"]; nf = meta["node_fields"]; k = len(nf)
nodes = d["nodes"]; strings = d["strings"]
iN, iS = nf.index("name"), nf.index("self_size")
cnt = collections.Counter(); size = collections.Counter()
for i in range(0, len(nodes), k):
    t = strings[nodes[i + iN]]; cnt[t] += 1; size[t] += nodes[i + iS]
json.dump({"counts": {t: [c, size[t]] for t, c in cnt.items()}}, open(sys.argv[2], "w"))
print(len(cnt), "distinct names")
