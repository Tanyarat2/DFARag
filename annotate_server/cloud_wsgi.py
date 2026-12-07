"""WSGI hosting for the existing annotation routes; requires a shared password.

On the host, run: python annotate_server/cloud_wsgi.py --set-password
The /cloud/backup endpoint downloads saved annotation files as a ZIP.
"""
import argparse
import base64
from email.message import Message
import getpass
import hashlib
import hmac
import io
import json
from pathlib import Path
import secrets
import sys
import threading
from urllib.parse import quote
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from annotation_server import make_handler

ROOT = HERE.parent
CREDENTIALS = HERE / '.cloud_credentials.json'
MAX_BODY = 4 * 1024 * 1024


def create_application(root=ROOT, credentials=CREDENTIALS):
    root, credentials = Path(root), Path(credentials)
    handler = make_handler(root / 'judge_run/runs', root / 'Annotate_result')
    lock = threading.RLock()

    class Request(handler):
        def __init__(self, environ):
            self.command = environ['REQUEST_METHOD']
            self.path = quote(environ.get('PATH_INFO', '/'), safe='/%:@')
            if environ.get('QUERY_STRING'):
                self.path += '?' + environ['QUERY_STRING']
            self.headers = Message()
            for name, value in environ.items():
                if name.startswith('HTTP_'):
                    self.headers[name[5:].replace('_', '-')] = value
            for name in ('CONTENT_TYPE', 'CONTENT_LENGTH'):
                if environ.get(name):
                    self.headers[name.replace('_', '-')] = environ[name]
            length = int(environ.get('CONTENT_LENGTH') or '0')
            if length < 0 or length > MAX_BODY:
                raise ValueError('Invalid body length')
            self.rfile = io.BytesIO(environ['wsgi.input'].read(length))
            self.wfile = io.BytesIO()
            self.status = '500 Internal Server Error'
            self.response_headers = []

        def send_response(self, code, message=None):
            self.status = f'{code} {message or self.responses.get(code, ("Unknown",))[0]}'

        def send_header(self, name, value):
            self.response_headers.append((name, str(value)))

        def end_headers(self):
            pass

    def response(start_response, status, body, headers=()):
        start_response(status, [('Content-Type', 'text/plain; charset=utf-8'),
                                ('Content-Length', str(len(body))),
                                ('Cache-Control', 'no-store'), *headers])
        return [body]

    def authorized(environ):
        saved = json.loads(credentials.read_text(encoding='utf-8'))
        try:
            scheme, token = environ.get('HTTP_AUTHORIZATION', '').split(' ', 1)
            if scheme.lower() != 'basic':
                return False
            user, password = base64.b64decode(token, validate=True).decode('utf-8').split(':', 1)
        except (ValueError, UnicodeError):
            return False
        digest = hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(saved['salt']), 260000).hex()
        return hmac.compare_digest(user, 'annotator') and hmac.compare_digest(digest, saved['hash'])

    def backup():
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
            paths = list((root / 'Annotate_result').glob('*/annotations_*.json'))
            paths += list((root / 'judge_run/runs').glob('*/annotations/*.json'))
            for path in sorted(paths):
                archive.write(path, path.relative_to(root).as_posix())
        return buffer.getvalue()

    def application(environ, start_response):
        if not credentials.is_file():
            return response(start_response, '503 Service Unavailable', b'Set the cloud password before using the app.')
        if not authorized(environ):
            return response(start_response, '401 Unauthorized', b'Login: annotator and your cloud password.',
                            [('WWW-Authenticate', 'Basic realm="DFARag", charset="UTF-8"')])
        method = environ.get('REQUEST_METHOD', 'GET')
        if method not in ('GET', 'POST'):
            return response(start_response, '405 Method Not Allowed', b'Use GET or POST.', [('Allow', 'GET, POST')])
        with lock:
            if environ.get('PATH_INFO') == '/cloud/backup' and method == 'GET':
                body = backup()
                start_response('200 OK', [('Content-Type', 'application/zip'),
                    ('Content-Disposition', 'attachment; filename="DFARag-cloud-annotations.zip"'),
                    ('Content-Length', str(len(body))), ('Cache-Control', 'no-store')])
                return [body]
            try:
                request = Request(environ)
            except ValueError:
                return response(start_response, '413 Content Too Large', b'Invalid or oversized request body.')
            getattr(request, 'do_' + method)()
            start_response(request.status, request.response_headers)
            return [request.wfile.getvalue()]

    return application


application = create_application()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--set-password', action='store_true', required=True)
    parser.parse_args()
    password = getpass.getpass('Cloud password (at least 12 characters): ')
    if len(password) < 12 or password != getpass.getpass('Repeat password: '):
        raise SystemExit('Passwords must match and have at least 12 characters.')
    salt = secrets.token_bytes(16)
    data = {'salt': salt.hex(), 'hash': hashlib.pbkdf2_hmac('sha256', password.encode(), salt, 260000).hex()}
    CREDENTIALS.write_text(json.dumps(data), encoding='utf-8')
    CREDENTIALS.chmod(0o600)
    print('Cloud login: annotator. Password saved on this host only.')
