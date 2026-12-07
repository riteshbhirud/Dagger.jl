import json, sys, collections, numpy as np
d = json.load(open(sys.argv[1])); meta = d["snapshot"]["meta"]; nf, ef = meta["node_fields"], meta["edge_fields"]
etypes = meta["edge_types"][0]; strings = d["strings"]; k = len(nf); ke = len(ef)
nodes = d["nodes"]; N = len(nodes) // k
iN, iE, iS = nf.index("name"), nf.index("edge_count"), nf.index("self_size")
name = [strings[nodes[i * k + iN]] for i in range(N)]
ecount = np.array(nodes[iE::k], dtype=np.int64); self_size = nodes[iS::k]
E = d["edges"]; to = np.array(E[ef.index("to_node")::ke], dtype=np.int64) // k
et = E[ef.index("type")::ke]; en = E[ef.index("name_or_index")::ke]
del d, E, nodes
off = np.zeros(N + 1, dtype=np.int64); off[1:] = np.cumsum(ecount)
parent = np.full(N, -1, dtype=np.int64); pedge = np.full(N, -1, dtype=np.int64); parent[0] = 0
fr = [0]
while fr:
    nx = []
    for u in fr:
        for e in range(off[u], off[u + 1]):
            v = to[e]
            if u == 0 and name[v] == "GC finalizer list roots": continue   # only strong holders
            if parent[v] == -1: parent[v] = u; pedge[v] = e; nx.append(v)
    fr = nx
def elabel(e):
    t = etypes[et[e]] if et[e] < len(etypes) else "?"
    return (strings[en[e]] if t in ("property", "internal", "binding") and 0 <= en[e] < len(strings) else f"[{en[e]}]")
def path(v):
    p = []
    while v != 0 and parent[v] != -1:
        p.append(f"{name[v][:70]} <-.{elabel(pedge[v])}-"); v = parent[v]
    return list(reversed(p))
out = {}
def chain(v):
    c = []
    while v != 0 and parent[v] != -1:
        c.append((v, name[v], elabel(pedge[v]))); v = parent[v]
    return list(reversed(c))
detail = collections.Counter(); taskset = collections.defaultdict(set)
for v in [i for i in range(N) if name[i] == "CUDACore.CuArray{Float64, 2, CUDACore.DeviceMemory}"]:
    if parent[v] == -1: continue
    c = chain(v)
    tasks = [x for x in c if x[1] == "Task"]
    holder = next((x[1] for x in c if x[2] == "local var"), "-")
    root = c[2][1][:60] if len(c) > 2 else c[0][1]
    t = tasks[0][0] if tasks else -1
    taskset[(root, holder)].add(t); detail[(root, holder)] += 1
out["_tasks"] = [[r, h, detail[(r, h)], len(taskset[(r, h)])] for (r, h) in detail]
for target in sys.argv[3:]:
    vs = [i for i in range(N) if name[i] == target]
    c = collections.Counter(); ex = {}
    for v in vs:
        if parent[v] == -1: c["(unreachable from root)"] += 1; continue
        p = path(v)
        key = " / ".join(x.split(" <-")[0][:45] + "." + x.split("<-.")[1].rstrip("-") for x in p[:5])
        c[key] += 1; ex.setdefault(key, p)
    out[target] = {"n": len(vs), "groups": [[k2, n2, ex.get(k2)] for k2, n2 in c.most_common(12)]}
json.dump(out, open(sys.argv[2], "w"), indent=1)
