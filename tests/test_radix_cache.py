from nanosglang.radix_cache import RadixCache


def test_radix_cache_reports_longest_prefix() -> None:
    cache = RadixCache()
    assert cache.insert([1, 2, 3]) == 0
    assert cache.longest_prefix([1, 2, 9]) == 2
    assert cache.insert([1, 2, 9]) == 2
