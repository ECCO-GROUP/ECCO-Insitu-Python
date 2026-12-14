"""The public site's assistant: the Anthropic message conversion, the Lambda handler's routes and limits, and the
compact bundle giving the tools' results unchanged. No network."""
import json

import numpy as np

from ecco_insitu.diagnostics.assistant import lambda_handler as L, server, tools


def test_anthropic_conversion_round_trip():
    msgs = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'q'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 't1', 'type': 'function', 'function': {'name': 'list_contents', 'arguments': '{}'}},
                {'id': 't2', 'type': 'function', 'function': {'name': 'explain', 'arguments': '{"topic": "05"}'}}]},
            {'role': 'tool', 'tool_call_id': 't1', 'content': '{}'}, {'role': 'tool', 'tool_call_id': 't2', 'content': '{}'}]
    schema = [{'type': 'function', 'function': {'name': 'x', 'description': 'd', 'parameters': {'type': 'object'}}}]
    system, out, tl = server.AnthropicModel._to_anthropic(msgs, schema)
    assert system == 'rules' and [m['role'] for m in out] == ['user', 'assistant', 'user']
    assert [b['tool_use_id'] for b in out[2]['content']] == ['t1', 't2']        # both results in one user turn
    assert out[1]['content'][1]['input'] == {'topic': '05'} and tl[0]['input_schema'] == {'type': 'object'}
    r = server.AnthropicModel._to_openai({'content': [{'type': 'text', 'text': 'hi'}, {'type': 'tool_use', 'id': 'u',
                                         'name': 'explain', 'input': {'topic': 'terms'}}], 'usage': {'input_tokens': 5}})
    m = r['choices'][0]['message']
    assert m['content'] == 'hi' and json.loads(m['tool_calls'][0]['function']['arguments']) == {'topic': 'terms'}


class _Model:
    def chat(self, messages, tools_):
        return {'choices': [{'message': {'role': 'assistant', 'content': 'ok'}}], 'usage': {}}


def _event(path, body=None, ip='1.2.3.4'):
    return {'rawPath': path, 'requestContext': {'http': {'method': 'POST' if body is not None else 'GET', 'sourceIp': ip}},
            'headers': {'x-forwarded-for': f'{ip}, 130.176.0.1'}, 'body': None if body is None else json.dumps(body)}


def test_handler_routes_and_limits(monkeypatch):
    logged = []
    monkeypatch.setattr(L, '_setup', lambda: (None, _Model()))
    monkeypatch.setattr(L, '_log', logged.append)
    monkeypatch.setenv('PER_VISITOR_HOUR', '2')
    monkeypatch.setenv('PER_DAY', '3')
    monkeypatch.delenv('ORIGIN_SECRET', raising=False)
    L._hits.clear(); L._day.update(date=None, n=0)
    st = L.handler(_event('/api/status'), None)
    assert st['statusCode'] == 200 and json.loads(st['body'])['notice'] == server.AI_NOTICE
    assert L.handler(_event('/api/ask', {'question': ''}), None)['statusCode'] == 400
    r = L.handler(_event('/api/ask', {'question': 'hello', 'view': {'page': 'report'}}), None)
    assert r['statusCode'] == 200 and json.loads(r['body'])['answer'] == 'ok' and logged[-1]['question'] == 'hello'
    assert L.handler(_event('/api/ask', {'question': 'again'}), None)['statusCode'] == 200
    assert L.handler(_event('/api/ask', {'question': 'third'}), None)['statusCode'] == 429      # per visitor
    assert L.handler(_event('/api/ask', {'question': 'q'}, ip='5.6.7.8'), None)['statusCode'] == 200
    assert L.handler(_event('/api/ask', {'question': 'q'}, ip='9.9.9.9'), None)['statusCode'] == 429  # per day


def test_bundle_reads_like_the_analysis():
    depth = np.array([5.0, 15.0])
    arrs = {'a03__a__T__unsplit__true__mean_depth': np.array([1.5, 2.0], np.float32),
            'a03__a__T__unsplit__true__count_depth': np.array([10, 4])}
    import io
    buf = io.BytesIO(); np.savez_compressed(buf, **arrs)
    files = {'meta.json': json.dumps({'sources': ['PFL'], 'cost_types': ['vs_clim'], 'depth': depth.tolist(),
                                      'years': [1992, 2026], 'bin_ll': None, 'area_names': [],
                                      'texts': {'analyses': {}, 'glossary': '', 'guide': []},
                                      'variables': {'PFL|vs_clim': sorted(arrs)}}).encode(),
             'PFL__vs_clim.npz': buf.getvalue()}
    B = tools.Bundle(files.__getitem__)
    res, views = tools.call(B, 'cost_vs_depth', {'src': 'PFL', 'cost_type': 'vs_clim', 'variable': 'T'})
    assert res['largest'] == {'depth_m': 15.0, 'value': 2.0} and res['mean_over_range'] == 1.64      # (15 + 8) / 14, 3 significant digits
    assert tools.call(B, 'list_contents', {})[0]['years'] == '1992-2026'
    assert 'error' in tools.call(B, 'cost_vs_depth', {'src': 'XBT', 'cost_type': 'vs_clim'})[0]


def test_handler_refuses_callers_without_the_origin_secret(monkeypatch):
    monkeypatch.setenv('ORIGIN_SECRET', 's3cret')
    assert L.handler(_event('/api/status'), None)['statusCode'] == 403
    ev = _event('/api/status'); ev['headers'] = {'x-origin-verify': 's3cret'}
    assert L.handler(ev, None)['statusCode'] == 200


def test_unanswered_mark_is_removed_and_reported():
    text, wish = server._unanswered('The site has no such plot.\n[unanswered: time series of obs and model in one bin]')
    assert text == 'The site has no such plot.' and wish == 'time series of obs and model in one bin'
    assert server._unanswered('A normal answer.') == ('A normal answer.', None)


def test_named_regions_are_fixed_boxes():
    from ecco_insitu.diagnostics.assistant import tools
    names = {nm for nm, *_ in tools.OCEAN_REGIONS}
    alias = {a: nm for nm, al, *_ in tools.OCEAN_REGIONS for a in al}
    assert alias['mid pacific'] == alias['central pacific'] == 'central tropical Pacific' in names
