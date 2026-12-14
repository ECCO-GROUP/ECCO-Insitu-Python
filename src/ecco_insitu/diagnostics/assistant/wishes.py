"""
``ecco-insitu assistant-wishes``: what the public site's visitors asked the assistant for that the site couldn't
answer, read from the assistant's private log (AWS CloudWatch). Each entry: when, the question, what the model said
the user wanted (its ``[unanswered: ...]`` mark) and any tool errors. Also lists every question, with ``--all``.

Needs the AWS sign-in (``aws login --profile ecco-site``).
"""
import argparse
import json
import os
import subprocess


def _events(group, region, profile, days):
    out = subprocess.run(['aws', 'logs', 'tail', group, '--region', region, '--since', f'{days}d', '--format', 'short'],
                         check=True, capture_output=True, text=True,
                         env=dict(os.environ, **({'AWS_PROFILE': profile} if profile else {}))).stdout
    for line in out.splitlines():
        i = line.find('{')
        if i >= 0:
            try:
                yield json.loads(line[i:])
            except ValueError:
                pass


def cli(argv=None):
    """List the assistant's unanswered questions (or all questions) from the last days."""
    p = argparse.ArgumentParser(description=__doc__.strip().split('\n\n')[0])
    p.add_argument('--days', type=int, default=30)
    p.add_argument('--all', action='store_true', help='every question, not only the unanswered ones')
    p.add_argument('--function', default='ecco-insitu-assistant')
    p.add_argument('--region', default='us-east-2')
    p.add_argument('--profile', default=os.environ.get('AWS_PROFILE', 'ecco-site'))
    a = p.parse_args(argv)
    n = 0
    for e in _events(f'/aws/lambda/{a.function}', a.region, a.profile, a.days):
        if a.all and 'question_log' in e:
            r = e['question_log']
            print(f"{r.get('t')}  {r.get('question')}\n    -> {(r.get('answer') or r.get('error') or '')[:300]}")
            n += 1
        elif not a.all and 'wish' in e:
            w = e['wish']
            print(f"{w['t']}  {w['question']}\n    wanted: {w.get('wanted') or '-'}"
                  + (f"\n    tool errors: {'; '.join(w['errors'])}" if w.get('errors') else ''))
            n += 1
    print(f'\n{n} {"questions" if a.all else "unanswered questions"} in the last {a.days} days')


if __name__ == '__main__':
    cli()
