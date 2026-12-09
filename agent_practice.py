"""第 29 天：模拟工具练习。先设计，再实现；运行 python3 agent_practice.py。"""

def query_with_retry(tool):
    """最多调用两次 tool；返回 (result, trace)。

    tool() 返回数字（包括 0）或 None（空结果），也可能抛 TimeoutError。
    trace 中每次成功写 'ok'，每次超时写 'timeout'；两次超时返回 'unknown'。
    不要把空结果或 0 当作超时。禁止真实网络操作。
    """
    raise NotImplementedError('请实现 query_with_retry')


def mock_tool(events):
    it = iter(events)
    def call():
        event = next(it)
        if event == 'timeout':
            raise TimeoutError()
        return event
    return call


def checks():
    cases = [([2], (2, ['ok'])), (['timeout', 'timeout'], ('unknown', ['timeout', 'timeout'])),
             ([None], (None, ['ok'])), ([0], (0, ['ok'])), (['timeout', 3], (3, ['timeout', 'ok']))]
    for events, expected in cases:
        actual = query_with_retry(mock_tool(events))
        assert actual == expected, (events, actual, expected)
    print('5 个模拟测试通过。请解释两个 timeout 的 trace。')

if __name__ == '__main__':
    checks()
