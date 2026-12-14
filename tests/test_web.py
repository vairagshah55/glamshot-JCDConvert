"""Smoke test for the web UI: starts the server in-process, uploads each format, previews, downloads."""
import json
import os
import struct
import sys
import tempfile
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import rhino3dm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))
sys.path.insert(0, here)
import make_fake_igs  # noqa: E402
from jcd23dm.web import Handler  # noqa: E402

srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
base = f"http://127.0.0.1:{srv.server_address[1]}"
threading.Thread(target=srv.serve_forever, daemon=True).start()


def upload(name, data, convert=True):
    """Upload (preview of the original only), then convert unless the file is already .3dm."""
    j = json.load(urllib.request.urlopen(urllib.request.Request(f"{base}/upload?name={name}", data=data, method="POST")))
    if convert and not j["converted"]:
        c = json.load(urllib.request.urlopen(urllib.request.Request(f"{base}/convert?uid={j['uid']}", data=b"", method="POST")))
        j["candidates"], j["log"] = c["candidates"], j["log"] + " " + c["log"]
    return j


def geom(cid):
    r = urllib.request.urlopen(f"{base}/geom?id={cid}")
    b = r.read()
    return struct.unpack("<4I", b[:16]), json.loads(urllib.parse.unquote(r.headers["X-Info"]))


import urllib.parse  # noqa: E402

assert urllib.request.urlopen(base + "/").status == 200
assert urllib.request.urlopen(base + "/static/three.module.js").status == 200

j = upload("fake.jcd", open(os.path.join(here, "fake.jcd"), "rb").read())
(nv, nf, ns, npts), _ = geom(j["candidates"][0]["id"])
print("jcd :", j["log"][:50], "|", nv, "verts", nf, "tris")
assert nf == 336
assert j["candidates"][0]["orig"]
assert struct.unpack("<4I", urllib.request.urlopen(f"{base}/geom?id={j['candidates'][0]['id']}&src=orig").read()[:16])[1] == 336

j = upload("part.igs", make_fake_igs.build().encode(), convert=False)
cid = j["candidates"][0]["id"]
assert j["candidates"][0]["orig"] and not j["converted"]
try:  # result must not exist before Convert is pressed
    urllib.request.urlopen(f"{base}/geom?id={cid}")
    raise SystemExit("result available before convert")
except urllib.error.HTTPError as e:
    assert e.code == 404
assert urllib.request.urlopen(f"{base}/geom?id={cid}&src=orig").status == 200
j = upload("part.igs", make_fake_igs.build().encode())
(nv, nf, ns, npts), info = geom(j["candidates"][0]["id"])
print("igs :", j["log"][:60], "|", nv, "verts", nf, "tris", ns, "segs", npts, "pts", info["counts"])
assert nf > 0 and ns > 0 and npts == 1

assert j["candidates"][0]["orig"]
ob = urllib.request.urlopen(f"{base}/geom?id={j['candidates'][0]['id']}&src=orig").read()
onv, onf, ons, onp = struct.unpack("<4I", ob[:16])
print("orig:", onv, "verts", onf, "tris", ons, "segs")
assert onf > 0 and ons > 0

blob = urllib.request.urlopen(f"{base}/download?id={j['candidates'][0]['id']}&name=x.3dm").read()
j2 = upload("again.3dm", blob)  # a .3dm can be dropped back in
assert j2["converted"] and not j2["candidates"][0]["orig"]
(nv2, nf2, ns2, np2), _ = geom(j2["candidates"][0]["id"])
print("3dm :", j2["log"], "|", nf2, "tris")
assert (nf2, ns2) == (nf, ns)

try:
    upload("x.jcd", b"junk")
except urllib.error.HTTPError as e:
    print("junk ->", e.code)
    assert e.code == 400
srv.shutdown()
print("WEB OK")
