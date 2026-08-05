"""Shared fakes for grading-related unit tests (no real network calls)."""


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, responses=None, fail_times=0):
        self.responses = list(responses or [])
        self.calls = []
        self.fail_times = fail_times

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("simulated transient failure")
        content = self.responses.pop(0) if self.responses else '{"total_score": 1, "max_score": 1, "rules": []}'
        return _FakeResponse(content)


class _FakeChat:
    def __init__(self, completions):
        self.completions = completions


class FakeAzureClient:
    def __init__(self, responses=None, fail_times=0):
        self.completions = _FakeCompletions(responses, fail_times)
        self.chat = _FakeChat(self.completions)
