from app.ollama import split_messages


def test_system_is_split_off():
    system, history = split_messages(
        [{"role": "system", "content": "Jarvis"}, {"role": "user", "content": "Hoi"}]
    )
    assert system == "Jarvis"
    assert history == [{"role": "user", "content": "Hoi"}]


def test_history_starts_with_user_and_has_no_empty_messages():
    _, history = split_messages(
        [
            {"role": "assistant", "content": "Meneer?"},
            {"role": "user", "content": "Hoi"},
            {"role": "assistant", "content": " "},
            {"role": "tool", "content": "x"},
            {"role": "user", "content": "Nog eens"},
        ]
    )
    assert [m["content"] for m in history] == ["Hoi", "Nog eens"]
