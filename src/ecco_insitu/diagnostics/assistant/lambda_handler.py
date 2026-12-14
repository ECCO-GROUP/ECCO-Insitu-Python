"""
The public site's assistant: an AWS Lambda function behind the site's CloudFront address (``/api/*``).

- ``GET /api/status``: {"ok", "model", "notice", "bin_viewer"}; the question box appears only when this answers;
- ``POST /api/ask`` {"question", "view"}: :func:`server.answer` with Anthropic's API on the compact bundle
  (:mod:`bundle`) of the published analysis, with the limits below; every question is logged (one JSON line in the
  function's CloudWatch log, which is private: ``aws logs tail /aws/lambda/<function>``). Questions no tool could
  answer (the model's "[unanswered: ...]" mark) or whose tools failed also get a ``wish`` line: the list of what
  users asked for that the site doesn't have (``ecco-insitu assistant-wishes``).

Settings (the function's environment): ``BUNDLE`` (s3://bucket/prefix of the bundle), ``KEY_PARAM`` (the SSM SecureString holding the Anthropic API key), ``MODEL``, ``BIN_VIEWER`` (the
data viewer's address, for links), ``PER_VISITOR_HOUR``, ``PER_DAY`` (questions; the counts live in the warm
function's memory, so they are approximate across cold starts, and the account's prepaid credit is the hard cap),
``ORIGIN_SECRET`` (CloudFront adds it as the header ``x-origin-verify``; other callers are refused).
Only the standard library, numpy and boto3 (in the Lambda runtime). Deployed as in docs/planning/llm_assistant.md.
"""
import json
import os
import time
from collections import defaultdict, deque

import boto3

from ecco_insitu.diagnostics.assistant import server, tools

_state = {}
_hits = defaultdict(deque)        # visitor -> times of their questions in the last hour
_day = {'date': None, 'n': 0}


def _s3():
    if 's3' not in _state:
        _state['s3'] = boto3.client('s3')
    return _state['s3']


def _split(url):
    b, _, p = url.removeprefix('s3://').partition('/')
    return b, p.rstrip('/')


def _setup():
    if 'A' not in _state:
        bucket, prefix = _split(os.environ['BUNDLE'])
        _state['A'] = tools.Bundle(lambda name: _s3().get_object(Bucket=bucket, Key=f'{prefix}/{name}')['Body'].read())
        key = boto3.client('ssm').get_parameter(Name=os.environ['KEY_PARAM'], WithDecryption=True)['Parameter']['Value']
        _state['model'] = server.AnthropicModel(key, os.environ.get('MODEL', 'claude-haiku-5-5'))
    return _state['A'], _state['model']


def _log(rec):
    print(json.dumps({'question_log': rec}))


def _limited(visitor):
    """A message if a limit is reached, else None (and the question is counted)."""
    now, today = time.time(), time.strftime('%Y-%m-%d', time.gmtime())
    if _day['date'] != today:
        _day.update(date=today, n=0)
    if _day['n'] >= int(os.environ.get('PER_DAY', 200)):
        return 'The assistant has answered its questions for today; please try again tomorrow.'
    h = _hits[visitor]
    while h and now - h[0] > 3600:
        h.popleft()
    if len(h) >= int(os.environ.get('PER_VISITOR_HOUR', 20)):
        return 'You have asked many questions in the last hour; please wait a little.'
    h.append(now)
    _day['n'] += 1
    return None


def _resp(code, obj):
    return {'statusCode': code, 'headers': {'Content-Type': 'application/json', 'Cache-Control': 'no-store'},
            'body': json.dumps(obj)}


def handler(event, context):
    """Lambda function URL / API Gateway (payload 2.0) events."""
    http = event.get('requestContext', {}).get('http', {})
    method, path = http.get('method', 'GET'), event.get('rawPath', '')
    headers = event.get('headers') or {}
    secret = os.environ.get('ORIGIN_SECRET')
    if secret and headers.get('x-origin-verify') != secret:
        return _resp(403, {'error': 'forbidden'})
    if path.endswith('/status'):
        return _resp(200, {'ok': True, 'offline': False, 'model': os.environ.get('MODEL', 'claude-haiku-5-5'),
                           'notice': server.AI_NOTICE, 'bin_viewer': os.environ.get('BIN_VIEWER')})
    if method != 'POST' or not path.endswith('/ask'):
        return _resp(404, {'error': 'not found'})
    try:
        body = event.get('body') or '{}'
        if event.get('isBase64Encoded'):
            import base64
            body = base64.b64decode(body).decode()
        req = json.loads(body)
    except (ValueError, TypeError):
        return _resp(400, {'error': 'bad request'})
    q = str(req.get('question') or '').strip()[:2000]
    if not q:
        return _resp(400, {'error': 'empty question'})
    # the visitor: the first address CloudFront forwards (the function sees CloudFront's own address as sourceIp)
    visitor = (headers.get('x-forwarded-for') or http.get('sourceIp') or '?').split(',')[0].strip()
    msg = _limited(visitor)
    if msg:
        return _resp(429, {'error': msg})
    view = req.get('view') if isinstance(req.get('view'), dict) else None
    t = time.time()
    rec = {'t': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'question': q, 'view': view, 'calls': []}
    try:
        A, model = _setup()
        out = server.answer(A, model, q, view, log=lambda m: rec['calls'].append(m[:400]))
    except Exception as e:                       # report, don't leak details
        rec['error'] = f'{type(e).__name__}: {e}'[:500]
        _log(rec)
        return _resp(502, {'error': 'The assistant could not answer just now; please try again later.'})
    rec.update(answer=out.get('answer'), usage=out.get('usage'), seconds=round(time.time() - t, 1),
               unanswered=out.get('unanswered'),
               errors=[c['error'] for c in out.get('tool_calls', []) if c.get('error')] or None)
    _log(rec)
    if rec['unanswered'] or rec['errors']:       # a separate line, so the wish list is one search away
        print(json.dumps({'wish': {'t': rec['t'], 'question': q, 'wanted': rec['unanswered'], 'errors': rec['errors']}}))
    out.pop('usage', None)
    out.pop('unanswered', None)
    return _resp(200, out)
