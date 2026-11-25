"""Record, as an artifact, which CKKS parameter sets this network can use.

The paper states that n=2^13 is infeasible at any activation degree and that
n=2^14 cannot run the degree-7 network. Until now those statements only lived
in code comments. This script attempts each configuration and writes the exact
outcome (success or the library's error message) to a JSON file.

Checks:
  1. Context construction for each (n, coefficient chain) pair the design needs.
  2. A real forward pass of the degree-7 network on the deepest chain that fits
     n=2^14's 128-bit budget, to see where it fails.

Run: python scripts/param_feasibility.py --out cluster_results/param_feasibility.json
"""
import argparse
import json
import platform
import time
import traceback
from importlib import metadata

import numpy as np
import tenseal as ts

from src.he_inference import PARAM_SETS, build_context, fit_chebyshev_relu, _powers_balanced

# 128-bit-security max total coefficient-modulus bits (HomomorphicEncryption.org
# standard table, also SEAL's admission check).
MAX_BITS_128 = {8192: 218, 16384: 438, 32768: 881}

CHAINS = {
    "deg3 depth (13 levels), 24-bit primes": [40] + [24] * 11 + [40],
    "deg7 depth (16 levels), 40-bit primes": [60] + [40] * 16 + [60],
}


def try_context(n, chain):
    record = {"n": n, "chain_bits": sum(chain), "chain_primes": len(chain),
              "budget_128bit": MAX_BITS_128[n]}
    started = time.perf_counter()
    try:
        ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=n, coeff_mod_bit_sizes=chain)
        record.update(constructed=True, error=None)
        del ctx
    except Exception as error:  # library raises ValueError/RuntimeError variants
        record.update(constructed=False, error=f"{type(error).__name__}: {error}")
    record["seconds"] = round(time.perf_counter() - started, 3)
    return record


def deg7_on_n14_forward():
    """Degree-7 activation on n=2^14's admissible (13-level) chain, 4 features."""
    params = PARAM_SETS[14]
    ctx = build_context(params["poly_modulus_degree"], params["coeff_mod_bit_sizes"])
    ctx.generate_relin_keys()
    coeffs, _, _ = fit_chebyshev_relu(7)
    rng = np.random.default_rng(0)
    x = [ts.ckks_vector(ctx, rng.uniform(-1, 1, 64).tolist()) for _ in range(4)]
    h = x
    layer = 0
    try:
        for layer in range(1, 4):  # three hidden layers with activation, as in the model
            acc = h[0] * 0.5
            for v in h[1:]:
                acc = acc + v * 0.5
            powers = _powers_balanced(acc, 7)
            out = acc * 0.0 + float(coeffs[0])
            for k in range(1, len(coeffs)):
                if abs(coeffs[k]) > 1e-12:
                    out = out + powers[k] * float(coeffs[k])
            h = [out] * 4
        return {"completed": True, "failed_at_hidden_layer": None, "error": None}
    except Exception as error:
        return {"completed": False, "failed_at_hidden_layer": layer,
                "error": f"{type(error).__name__}: {error}"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="cluster_results/param_feasibility.json")
    args = parser.parse_args()

    results = {
        "tenseal": metadata.version("tenseal"),
        "python": platform.python_version(),
        "host": platform.node(),
        "context_construction": [],
    }
    for n in (8192, 16384, 32768):
        for label, chain in CHAINS.items():
            record = try_context(n, chain)
            record["chain"] = label
            results["context_construction"].append(record)
    try:
        results["deg7_forward_on_n14"] = deg7_on_n14_forward()
    except Exception:
        results["deg7_forward_on_n14"] = {"completed": False, "error": traceback.format_exc()}

    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
    for r in results["context_construction"]:
        status = "OK" if r["constructed"] else r["error"]
        print(f"n={r['n']:>5} {r['chain']:<40} {r['chain_bits']:>3}/{r['budget_128bit']} bits -> {status}")
    print("deg7 forward on n=2^14:", results["deg7_forward_on_n14"])
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
