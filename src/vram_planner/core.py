GIB = 1024 ** 3
QUANTS = {"fp16": 16.0, "q8": 8.5, "q6_k": 6.6, "q5_k_m": 5.7, "q4_k_m": 4.8, "q3_k_m": 3.9}


def weight_gib(params_billion, bits_per_weight, overhead=1.04):
    return params_billion * 1e9 * bits_per_weight / 8 * overhead / GIB


def kv_cache_gib(layers, kv_heads, head_dim, context, batch=1, bytes_per_element=2):
    values_per_token = layers * kv_heads * head_dim * 2
    return values_per_token * context * batch * bytes_per_element / GIB


def estimate(params_billion, bits_per_weight, context, gpu_memory_gib, layers=32, kv_heads=8, head_dim=128, batch=1, runtime_overhead_gib=1.0):
    weights = weight_gib(params_billion, bits_per_weight)
    kv = kv_cache_gib(layers, kv_heads, head_dim, context, batch)
    total = weights + kv + runtime_overhead_gib
    return {
        "weights_gib": weights,
        "kv_cache_gib": kv,
        "runtime_overhead_gib": runtime_overhead_gib,
        "total_gib": total,
        "gpu_memory_gib": gpu_memory_gib,
        "headroom_gib": gpu_memory_gib - total,
        "fits": total <= gpu_memory_gib,
    }


def compare_quants(params_billion, context, gpu_memory_gib, layers=32, kv_heads=8, head_dim=128,
                   batch=1, runtime_overhead_gib=1.0):
    return [{
        "quantization": name,
        "bits_per_weight": bits,
        **estimate(params_billion, bits, context, gpu_memory_gib, layers, kv_heads, head_dim,
                   batch=batch, runtime_overhead_gib=runtime_overhead_gib),
    } for name, bits in QUANTS.items()]


def comparison_table(rows):
    lines = ["| Quantization | Bits | Weights GiB | KV GiB | Total GiB | Headroom GiB | Fits |", "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in rows:
        lines.append("| {} | {:.1f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {} |".format(
            row["quantization"], row["bits_per_weight"], row["weights_gib"], row["kv_cache_gib"], row["total_gib"], row["headroom_gib"], "yes" if row["fits"] else "no"))
    return "\n".join(lines)
