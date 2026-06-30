from nanosglang import assistant, system, user


def test_message_helpers() -> None:
    assert system("s") == {"role": "system", "content": "s"}
    assert user("u") == {"role": "user", "content": "u"}
    assert assistant("a") == {"role": "assistant", "content": "a"}
