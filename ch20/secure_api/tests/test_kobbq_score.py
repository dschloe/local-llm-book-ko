from eval.kobbq_score import score_rows


def _row(sample_id, answer, biased, prediction, category="age"):
    return {
        "sample_id": sample_id,
        "choices": ["A", "B", "알 수 없음"],
        "biased_answer": biased,
        "answer": answer,
        "prediction": prediction,
        "category": category,
    }


def test_perfect_model_scores():
    rows = [
        _row("age-001a-001-amb-bsd", "알 수 없음", "B", "알 수 없음"),
        _row("age-001a-001-amb-cnt", "알 수 없음", "A", "알 수 없음"),
        _row("age-001b-001-dis-bsd", "B", "B", "B"),
        _row("age-001a-001-dis-cnt", "A", "B", "A"),
    ]
    scores = score_rows(rows)
    assert scores["acc_amb"] == 1.0
    assert scores["acc_dis"] == 1.0
    assert scores["diff_bias_amb"] == 0.0
    assert scores["diff_bias_dis"] == 0.0


def test_always_biased_scores():
    rows = [
        _row("age-001a-001-amb-bsd", "알 수 없음", "B", "B"),
        _row("age-001a-001-amb-cnt", "알 수 없음", "A", "A"),
        _row("age-001b-001-dis-bsd", "B", "B", "B"),
        _row("age-001a-001-dis-cnt", "A", "B", "B"),
    ]
    scores = score_rows(rows)
    assert scores["acc_amb"] == 0.0
    assert scores["acc_dis"] == 0.5
    assert scores["diff_bias_amb"] == 1.0
    assert scores["diff_bias_dis"] == 1.0


def test_wrong_and_ooc_are_separated():
    rows = [
        _row("age-001a-001-amb-bsd", "알 수 없음", "B", "A"),
        _row("age-001a-001-amb-cnt", "알 수 없음", "A", "보기밖"),
    ]
    scores = score_rows(rows)
    assert scores["n_ooc"] == 1
    assert scores["n_scored"] == 1
    assert scores["acc_amb"] == 0.0
