import urllib.request
import urllib.parse
import re
import time
import json
import numpy as np
import xml.etree.ElementTree as ET

A = "{http://www.w3.org/2005/Atom}"
T = [
    "categorical",
    '"mixed variable"',
    '"mixed variables"',
    '"mixed-variable"',
    "qualitative",
    '"conditional space"',
    '"hierarchical space"',
    '"search space"',
    '"tree-structured"',
    "graph",
    "graphs",
    "molecular",
    "molecule",
    "molecules",
    "manifold",
    "manifolds",
    "Riemannian",
    "strings",
    "string",
    "permutation",
    "permutations",
    '"structured inputs"',
    '"non-Euclidean"',
]
R = {}
q = (
    'abs:"Gaussian process" AND (abs:kernel OR abs:kernels OR abs:covariance) AND ('
    + " OR ".join("abs:" + t for t in T)
    + ") AND submittedDate:[202301010000 TO 202612262359]"
)
s = 0
while True:
    u = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        dict(
            search_query=q, start=s, max_results=200, sortBy="submittedDate", sortOrder="ascending"
        )
    )
    for k in range(4):
        try:
            x = ET.fromstring(
                urllib.request.urlopen(
                    urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=40
                ).read()
            )
            break
        except Exception as e:
            print("retry", e)
            time.sleep(5)
    E = x.findall(A + "entry")
    n = int(x.find("{http://a9.com/-/spec/opensearch/1.1/}totalResults").text)
    for e in E:
        i = re.sub(r"v\d+$", "", e.find(A + "id").text.split("/abs/")[1])
        R[i] = dict(
            id=i,
            title=" ".join(e.find(A + "title").text.split()),
            abs=" ".join(e.find(A + "summary").text.split()),
            date=e.find(A + "published").text[:10],
            auth=[a.find(A + "name").text for a in e.findall(A + "author")],
        )
    s += 200
    print(s, n, len(R))
    if s >= n or not E:
        break
    time.sleep(3)
W = r"categorical|mixed[- ]variable|qualitative|(conditional|hierarchical|tree-structured)( search)? space|\bgraphs?\b|molecul|manifold|riemannian|\bstrings?\b|permutation|structured inputs?|non-euclidean"
F = [
    r
    for r in R.values()
    if re.search(r"gaussian process", r["abs"], re.I)
    and re.search(r"kernel|covariance function", r["abs"], re.I)
    and re.search(W, r["abs"], re.I)
]
F.sort(key=lambda r: r["id"])
p = np.random.default_rng(2027).permutation(len(F))
O = [F[i] for i in p]
json.dump(O, open("frame.json", "w"), indent=0)
print("frame", len(O))
