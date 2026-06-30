import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanosglang.radix_cache import RadixCache


if __name__ == "__main__":
    cache = RadixCache()
    a = [1, 2, 3, 4, 5]
    b = [1, 2, 3, 9]
    print("insert a, hit =", cache.insert(a))
    print("insert b, hit =", cache.insert(b))
    print("tree rows:")
    for path, count in cache.dump():
        print(path, "count=", count)
