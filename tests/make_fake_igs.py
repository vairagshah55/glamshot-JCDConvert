"""Write a small synthetic IGES file exercising every supported entity. NOT a real CAD export."""
import sys

G = ("1H,,1H;,4Htest,8Hfake.igs,6Hsystem,6Hv1.0,32,38,6,308,15,4Htest,1.,2,2HMM,1,0.01,"
     "13H260101.000000,0.001,100.,6Hauthor,3Horg,11,0;")

# (type, form, params, transform DE, status)
ENTS = [
    (124, 0, "1,0,0,100,0,1,0,0,0,0,1,0", 0, "00010000"),      # DE1  translate +100 in X (subordinate)
    (110, 0, "0,0,0,10,0,0", 1, "00000000"),                    # DE3  line, moved by DE1
    (100, 0, "0,0,0,5,0,0,5", 0, "00000000"),                   # DE5  quarter arc r=5
    (100, 0, "0,20,0,25,0,25,0", 0, "00000000"),                # DE7  full circle
    (126, 0, "2,2,0,0,1,0,0,0,0,1,1,1,1,0.7071067811865476,1,"  # DE9  rational quarter circle
             "1,0,0,1,1,0,0,1,0,0,1,0,0,0,1", 0, "00000000"),
    (128, 0, "1,1,1,1,0,0,1,0,0,0,0,1,1,0,0,1,1,1,1,1,1,"         # DE11 bilinear patch (subordinate)
             "0,0,0,10,0,0,0,10,0,10,10,5,0,1,0,1", 0, "00010000"),
    (144, 0, "11,0,0,0", 0, "00000000"),                        # DE13 trimmed surface -> DE11
    (106, 12, "2,3,0,0,0,5,0,0,5,5,3", 0, "00000000"),          # DE15 3D polyline
    (116, 0, "1,2,3", 0, "00000000"),                           # DE17 point
    (186, 0, "1,2,3", 0, "00000000"),                           # DE19 unsupported (solid)
]


def build():
    S = ["{:<72}S{:>7}".format("fake", 1)]
    gs = [G[i : i + 72] for i in range(0, len(G), 72)]
    Gl = ["{:<72}G{:>7}".format(t, i + 1) for i, t in enumerate(gs)]
    D, P, pseq = [], [], 1
    for k, (t, form, params, xf, status) in enumerate(ENTS):
        text = f"{t},{params};"
        chunks = [text[i : i + 64] for i in range(0, len(text), 64)]
        de = 2 * k + 1
        D.append("{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}D{:>7}".format(t, pseq, 0, 0, 0, 0, xf, 0, status, de))
        D.append("{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}D{:>7}".format(t, 0, 0, len(chunks), form, "", "", "", "", de + 1))
        for c in chunks:
            P.append("{:<64}{:>8}P{:>7}".format(c, de, pseq))
            pseq += 1
    T = "S{:>7}G{:>7}D{:>7}P{:>7}{:>40}T{:>7}".format(len(S), len(Gl), len(D), len(P), "", 1)
    return "\n".join(S + Gl + D + P + [T]) + "\n"


if __name__ == "__main__":
    open(sys.argv[1], "w", newline="\n").write(build())
