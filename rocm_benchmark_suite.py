import time, argparse, torch, json

def bench_matmul(device, dtype, size=4096, iters=100):
    a = torch.randn(size, size, device=device, dtype=dtype)
    b = torch.randn(size, size, device=device, dtype=dtype)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        torch.matmul(a, b)
    torch.cuda.synchronize()
    return {"op": f"matmul_{size}", "dtype": str(dtype), "time_s": time.perf_counter() - start}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    print(f"Benchmark - {torch.cuda.get_device_name(0)}")
    for dt in [torch.float32, torch.float16]:
        r = bench_matmul(torch.device(a.device), dt)
        print(f"  MatMul {r['dtype']}: {r['time_s']:.2f}s")

if __name__ == "__main__":
    main()
