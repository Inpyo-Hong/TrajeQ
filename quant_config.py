from collections import Counter

def get_layer_precision(layer_name: str, default_w_bits: int, default_a_bits: int):
    for kw in ('to_q', 'to_k', 'to_v', 'to_out', 'proj_out', 'norm'):
        if kw in layer_name:
            return 16, 16
    return default_w_bits, default_a_bits


def print_quantization_summary(layer_configs: dict):
    w_bits_count = Counter()
    a_bits_count = Counter()

    for name, (w_bits, a_bits) in layer_configs.items():
        w_bits_count[w_bits] += 1
        a_bits_count[a_bits] += 1

    print("\n" + "=" * 70)
    print("MIXED-PRECISION QUANTIZATION SUMMARY")
    print("=" * 70)

    print("\nWeight Bit Distribution:")
    for bits in sorted(w_bits_count.keys(), reverse=True):
        count = w_bits_count[bits]
        pct = count / len(layer_configs) * 100
        print(f"  W{bits:2d}: {count:4d} layers ({pct:5.1f}%)")

    print("\nActivation Bit Distribution:")
    for bits in sorted(a_bits_count.keys(), reverse=True):
        count = a_bits_count[bits]
        pct = count / len(layer_configs) * 100
        print(f"  A{bits:2d}: {count:4d} layers ({pct:5.1f}%)")

    print("\nSensitive Layers (high precision):")
    sensitive_count = 0
    for name, (w_bits, a_bits) in layer_configs.items():
        if w_bits > 8 or a_bits > 8:
            sensitive_count += 1
            if sensitive_count <= 10:
                print(f"  {name[:60]:60s} W{w_bits}/A{a_bits}")

    if sensitive_count > 10:
        print(f"  ... and {sensitive_count - 10} more")

    print("=" * 70 + "\n")
