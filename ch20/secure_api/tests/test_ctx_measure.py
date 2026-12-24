from eval.measure_ctx import context_fits


def test_truncated_count_is_not_fit():
    # 4096에서 2050으로 잘려도 8192의 4238이 창을 넘으면 들어가지 않음
    assert context_fits(2050, 4096, untruncated_count=4238) is False
    assert context_fits(4238, 8192, untruncated_count=4238) is True
    assert context_fits(3989, 4096, untruncated_count=3989) is True
