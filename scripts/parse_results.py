"""Parse rebuttal_results/*.txt micro-benchmark logs into tables with FlowTT speedups."""
import glob, os, re

RESDIR = "embedding_test/rebuttal_results"
METHODS = ["flowtt", "ecorec", "elrec", "fbttrec"]
PAT = re.compile(r"(?:FWD time|Train step time):\s*([\d.]+)\s*ms.*?Peak Memory:\s*([\d.]+)\s*MB")
FN = re.compile(r"^(.*?)_(flowtt|ecorec|elrec|fbttrec)_([a-z0-9.]+)_d(\d+)_r([0-9_]+)_(inf|train)\.txt$")


def load():
    rows = {}
    for f in glob.glob(os.path.join(RESDIR, "*.txt")):
        m = FN.match(os.path.basename(f))
        if not m:
            continue
        tag, method, ds, dim, rank, mode = m.groups()
        mm = PAT.search(open(f).read())
        if mm:
            rows[(tag, ds, dim, rank, mode, method)] = (float(mm.group(1)), float(mm.group(2)))
    return rows


def row_line(label, getter):
    """getter(method) -> (time, mem) or None"""
    vals = {m: getter(m) for m in METHODS}
    cells = "".join(f"{vals[m][0]:>10.2f}" if vals[m] else f"{'--':>10s}" for m in METHODS)
    ft = vals["flowtt"]
    base = [vals[m][0] for m in METHODS if m != "flowtt" and vals[m]]
    if ft and base:
        bb = min(base)
        extra = f"{bb:>12.2f}{bb/ft[0]:>10.2f}x"
    else:
        extra = f"{'--':>12s}{'--':>11s}"
    print(f"{label:14s}{cells}{extra}")


def header(title):
    print(f"\n### {title}")
    print(f"{'config':14s}" + "".join(f"{m:>10s}" for m in METHODS) + f"{'best_base':>12s}{'FT/best':>11s}")


def main():
    rows = load()
    print(f"loaded {len(rows)} datapoints\n" + "=" * 70)

    cfgs = [("d16,r32", "meta788", "16", "32_32"), ("d32,r8", "meta788", "32", "8_8"),
            ("d32,r16", "meta788", "32", "16_16"), ("d32,r32", "meta788", "32", "32_32"),
            ("d32,r64", "meta788", "32", "64_64"), ("d64,r32", "meta788", "64", "32_32")]
    for mode in ["inf", "train"]:
        header(f"Exp1 rank/dim sweep Meta-788 [{mode}] ms")
        for lbl, ds, dim, rank in cfgs:
            row_line(lbl, lambda m, ds=ds, dim=dim, rank=rank: rows.get(("exp1", ds, dim, rank, mode, m)))

    for mode in ["inf", "train"]:
        header(f"Exp2 zipf skew sensitivity [{mode}] ms (d32,r32)")
        for z in ["1.1", "1.5", "2.0", "3.0"]:
            row_line(f"zipf-{z}", lambda m, z=z: rows.get((f"exp2zipf{z}", "zipf20", "32", "32_32", mode, m)))

    for mode in ["inf", "train"]:
        header(f"Exp5 real traces [{mode}] ms (d32,r32)")
        for ds in ["avazu22", "aliccp20"]:
            row_line(ds, lambda m, ds=ds: rows.get(("exp5", ds, "32", "32_32", mode, m)))


if __name__ == "__main__":
    main()
