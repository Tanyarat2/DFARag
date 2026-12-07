#!/usr/bin/env python3
"""Serve a local run picker and the latest annotation view for each judge run.

No database or API key is used by this server. Judge results are read-only;
human annotations are saved separately in each run's annotations/PS.json,
annotations/KH.json, and annotations/WN.json files.
"""

import argparse
from collections import OrderedDict
import errno
import gzip
import html
import json
import pathlib
import re
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_annotation as annotation  # noqa: E402
from annotation_store import AnnotationStore  # noqa: E402
from corpus_store import CORPUS_DIR, CorpusIndex, CorpusSearch  # noqa: E402
from conversation_numbers import REGISTRY_PATH  # noqa: E402
from agreement_results import build_results, results_page  # noqa: E402
from make_result_review import annotation_snapshot, annotation_version, build_review, render as render_review
from run_catalog import DATASETS, DEFAULT_DATASET, archived_run, dataset_for_run, runs_for_dataset  # noqa: E402
from result_store import ResultStore, ReviewConflict  # noqa: E402

NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
JUDGES = ("mtrag",)



def initial_data(data):
    """Keep the first conversation ready; other turns carry only queue metadata."""
    first_id = data['rows'][0]['id'] if data['rows'] else None
    rows = []
    for row in data['rows']:
        if row['id'] == first_id:
            rows.append(row)
            continue
        view = row['judges']['mtrag']
        summary = {key: row[key] for key in
                   ('key', 'id', 'turn', 'n_turns', 'question', 'corpus_collection')}
        if 'conversation_number' in row:
            summary['conversation_number'] = row['conversation_number']
        summary['_summary'] = True
        summary['judges'] = {'mtrag': {key: view.get(key) for key in
                                     ('status', 'label', 'conditioned_score')}}
        rows.append(summary)
    corpus = {}
    for collection, store in data.get('corpus', {}).items():
        corpus[collection] = {key: value for key, value in store.items() if key != 'documents'}
        corpus[collection].update(documents=[], document_count=store.get('document_count', len(store.get('documents', []))),
                                  remote=True)
    return dict(data, rows=rows, corpus=corpus)



def available_runs(runs_dir):
    if not runs_dir.is_dir():
        return []
    rows = []
    for folder in sorted(runs_dir.iterdir(), key=lambda p: p.name.lower()):
        if not folder.is_dir() or not NAME_PATTERN.fullmatch(folder.name) or archived_run(folder.name):
            continue
        input_exists = (folder / "input.json").is_file()
        found = [name for name in JUDGES if any(path.is_file() for path in annotation.output_paths(folder, name))]
        if input_exists or found:
            rows.append({"name": folder.name, "has_input": input_exists, "judges": found,
                         "dataset": dataset_for_run(folder.name)})
    return rows


def picker_page(runs_dir):
    rows = available_runs(runs_dir)
    if rows:
        content = []
        for row in rows:
            name = html.escape(row["name"])
            statuses = " ".join("<span class='tag'>%s</span>" % html.escape(n) for n in row["judges"])
            if not statuses:
                statuses = "<span class='muted'>no judge output yet</span>"
            dataset = row['dataset']
            content.append("<div class='run'><a href='/run/%s'><strong>%s</strong></a>"
                           "<span>%s</span><span><a href='/review?dataset=%s&amp;method=%s'>Overview</a>"
                           " &middot; <a href='/results?dataset=%s&amp;method=%s'>Results</a></span></div>" %
                           (name, name, statuses, dataset, name, dataset, name))
        listing = "".join(content)
    else:
        listing = "<p class='muted'>No runs found yet. Create one with <code>python3 ../judge_run/run.py prepare --src conversation_vector --name pilot7_clapnq</code>.</p>"
    return """<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'><title>RAG judge runs</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f7;color:#1b1f23;font:15px system-ui,sans-serif}
main{max-width:900px;margin:36px auto;padding:0 18px}h1{font-size:25px;margin:0 0 8px}
p{line-height:1.55}.muted{color:#68717d}.runs{display:grid;gap:9px;margin-top:24px}
.run{display:grid;gap:8px;padding:14px;background:white;border:1px solid #d5d8de;border-radius:6px;color:inherit}
.run a{color:inherit;text-decoration:none}.run:hover{border-color:#27827c;box-shadow:0 3px 12px #1b1f2314}.run strong{font-size:16px}
.tag{display:inline-block;margin:0 5px 0 0;padding:3px 7px;border-radius:4px;background:#d9eee3;color:#205b38;font:12px ui-monospace,monospace}
code{background:#e9ebee;padding:2px 4px}
.actions{display:flex;gap:12px;align-items:center;margin-top:20px}button{padding:8px 12px;border:1px solid #b9c0c8;border-radius:4px;background:white;cursor:pointer}
</style></head><body><main><h1>RAG judge runs</h1>
<p class='muted'>Local run folders; no database or browser API key. The list refreshes automatically while this page is open. Select a run to annotate the judge outputs currently available.</p>
<div class='actions'><a href='/review?dataset=RAG'>Annotator overview and review</a><a href='/results?dataset=RAG'>Live agreement results</a><button onclick='location.reload()'>Refresh list</button><span class='muted'>This page checks for new runs every 10 seconds.</span></div>
<section class='runs'>%s</section>
</main><script>setTimeout(()=>location.reload(),10000)</script></body></html>""" % listing


def accepts_gzip(header):
    encodings = {}
    for part in header.lower().split(","):
        name, *parameters = part.strip().split(";")
        quality = 1.0
        for parameter in parameters:
            key, _, value = parameter.strip().partition("=")
            if key == "q":
                try:
                    quality = float(value)
                except ValueError:
                    quality = 0.0
        encodings[name] = quality
    return encodings.get("gzip", encodings.get("*", 0.0)) > 0


class RunPages:
    """Keep at most four rendered runs; refresh when their source files change."""

    def __init__(self):
        self.pages = OrderedDict()
        self.lock = threading.RLock()

    def get(self, work_dir):
        work_dir = pathlib.Path(work_dir).resolve()
        root = HERE.parent
        sources = [work_dir / "input.json", root / "judge_run" / "gold_support.json", REGISTRY_PATH]
        sources.extend(annotation.output_paths(work_dir, "mtrag"))
        sources.extend(pathlib.Path(filename) for filename, _mtime, _size
                       in annotation.conversation_snapshot(root / "conversation"))
        sources.extend(pathlib.Path(filename) for filename, _mtime, _size
                       in annotation.retrieval_snapshot(root / "conversation", work_dir))
        sources.extend(pathlib.Path(filename) for filename, _mtime, _size
                       in annotation.multi_turn_snapshot(annotation.selected_context_folder(work_dir)))
        sources.extend(sorted(CORPUS_DIR.glob('*.sqlite3')))
        with self.lock:
            snapshot = []
            for path in sources:
                try:
                    stat = path.stat()
                    version = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino)
                except FileNotFoundError:
                    version = None
                snapshot.append((str(path), version))
            cached = self.pages.get(work_dir)
            if cached is not None and cached[0] == snapshot:
                self.pages.move_to_end(work_dir)
                return cached[1]
            data = annotation.build_data(work_dir, live=True)
            data["annotation_api"] = "/api/annotations/" + work_dir.name
            live = initial_data(data)
            live["detail_api"] = "/api/conversation/" + work_dir.name
            live["corpus_api"] = "/api/corpus/" + work_dir.name
            dataset = dataset_for_run(work_dir.name)
            page = annotation.render_page(live)
            nav = ("<nav aria-label='Run navigation' style='padding:8px 24px;"
                   "background:#fff;border-bottom:1px solid #dce3e1;font:12px system-ui'>"
                   "<a href='/'>All runs</a> &nbsp; / &nbsp; <a href='/review?dataset=%s&amp;method=%s'>Annotator overview</a> &nbsp; / &nbsp; <a href='/results?dataset=%s&amp;method=%s'>Live agreement results</a> &nbsp; / &nbsp; "
                   "<a href='/run/%s'>Refresh latest judge outputs</a></nav>" %
                   (dataset, html.escape(work_dir.name, quote=True), dataset,
                    html.escape(work_dir.name, quote=True), html.escape(work_dir.name, quote=True)))
            payload = page.replace("<body>", "<body>" + nav, 1).encode("utf-8")
            conversations = {}
            for row in data["rows"]:
                conversations.setdefault(row["id"], []).append(row)
            result = {"payload": payload, "gzip": gzip.compress(payload, compresslevel=3, mtime=0),
                      "keys": frozenset(row["key"] for row in data["rows"]),
                      "rows": {row["key"]: row for row in data["rows"]},
                      "conversations": conversations, "corpus": data.get("corpus", {}),
                      "coverage": data.get("coverage", {}),
                      "search_indexes": {}, "search_lock": threading.RLock()}

            self.pages[work_dir] = (snapshot, result)
            self.pages.move_to_end(work_dir)
            while len(self.pages) > 4:
                self.pages.popitem(last=False)
            return result


def make_handler(runs_dir, results_dir=None):
    runs_dir = pathlib.Path(runs_dir)
    results_dir = pathlib.Path(results_dir) if results_dir is not None else HERE.parent / 'Annotate_result'
    store = AnnotationStore(runs_dir)
    result_store = ResultStore(results_dir, runs_dir)
    pages = RunPages()

    def review_data(dataset=DEFAULT_DATASET):
        def load_data(work_dir):
            cached = pages.get(work_dir)
            return {'rows': list(cached['rows'].values()), 'coverage': cached['coverage']}
        return build_review(results_dir, runs_dir, load_data, dataset)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path in ('/review', '/api/review/annotations', '/api/review/turn'):
                query = parse_qs(urlparse(self.path).query, keep_blank_values=True)
                dataset = query.get('dataset', [DEFAULT_DATASET])[0]
                try:
                    runs_for_dataset(dataset, runs_dir)
                except ValueError as exc:
                    self.respond_json(400, {'error': str(exc)})
                    return
                try:
                    data = review_data(dataset)
                    if path == '/review':
                        data['review_api'] = '/api/review'
                        data['review_version'] = annotation_snapshot(data)['version']
                        payload = render_review(data).encode('utf-8')
                        self.respond(200, payload, compressed=gzip.compress(payload, compresslevel=3, mtime=0))
                    elif path == '/api/review/annotations':
                        self.respond_json(200, annotation_snapshot(data))
                    else:
                        query = parse_qs(urlparse(self.path).query)
                        key = query.get('method', [''])[0] + ':' + query.get('id', [''])[0] + '#' + query.get('turn', [''])[0]
                        row = next((row for row in data['rows'] if row['key'] == key), None)
                        self.respond_json(200, {'row': row}) if row else self.respond_json(404, {'error': 'Turn not found.'})
                except (OSError, ValueError, RuntimeError, SystemExit) as exc:
                    self.respond_json(500, {'error': 'Could not load annotation review: ' + str(exc)})
                return
            if path == '/results':
                dataset = parse_qs(urlparse(self.path).query, keep_blank_values=True).get('dataset', [DEFAULT_DATASET])[0]
                try:
                    runs_for_dataset(dataset, runs_dir)
                except ValueError as exc:
                    self.respond_json(400, {'error': str(exc)})
                    return
                self.respond(200, results_page(dataset))
                return
            if path == '/api/results':
                query = parse_qs(urlparse(self.path).query, keep_blank_values=True)
                source, cohort = query.get('source', ['exports'])[0], query.get('cohort', ['union'])[0]
                dataset = query.get('dataset', [DEFAULT_DATASET])[0]
                if source not in ('exports', 'live') or cohort not in ('wn', 'union') or dataset not in DATASETS:
                    self.respond_json(400, {'error': 'Choose a valid dataset, source and cohort.'})
                    return
                try:
                    result = build_results(results_dir, runs_dir, source, cohort, dataset)
                except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                    self.respond_json(500, {'error': 'Could not read annotation results: ' + str(exc)})
                else:
                    self.respond_json(200, result)
                return
            api_match = re.fullmatch(r"/api/annotations/([^/]+)/([^/]+)", path)
            if api_match:
                try:
                    data = store.read(*api_match.groups())
                except FileNotFoundError:
                    self.respond_json(404, {"error": "Run not found."})
                except ValueError as exc:
                    self.respond_json(400, {"error": str(exc)})
                except (OSError, RuntimeError) as exc:
                    self.respond_json(500, {"error": str(exc)})
                else:
                    self.respond_json(200, data)
                return
            data_match = re.fullmatch(r"/api/(conversation|corpus)/([^/]+)", path)
            if data_match:
                kind, run = data_match.groups()
                if not NAME_PATTERN.fullmatch(run):
                    self.respond_json(400, {"error": "Invalid run name."})
                    return
                work_dir = runs_dir / run
                if not work_dir.is_dir():
                    self.respond_json(404, {"error": "Run not found."})
                    return
                query = parse_qs(urlparse(self.path).query, keep_blank_values=True)
                try:
                    cached = pages.get(work_dir)
                    if kind == "conversation":
                        rows = cached["conversations"].get(query.get("id", [""])[0])
                        if rows is None:
                            self.respond_json(404, {"error": "Conversation not found."})
                            return
                        result = {"rows": rows}
                    else:
                        row = cached["rows"].get(query.get("key", [""])[0])
                        if row is None:
                            self.respond_json(404, {"error": "Turn not found."})
                            return
                        collection = row["corpus_collection"]
                        with cached["search_lock"]:
                            if collection not in cached["search_indexes"]:
                                corpus_store = cached["corpus"].get(collection, {})
                                cached["search_indexes"][collection] = (CorpusIndex(CORPUS_DIR / (collection + '.sqlite3'))
                                    if corpus_store.get('kind') == 'ibm_corpus'
                                    else CorpusSearch(corpus_store.get("documents", [])))
                            index = cached["search_indexes"][collection]
                        first = cached["conversations"][row["id"]][0]
                        result = index.search(query.get("q", [""])[0], row["question"] + " " + first["question"], row['answer'])
                except (OSError, ValueError, SystemExit) as exc:
                    self.respond_json(500, {"error": str(exc)})
                else:
                    self.respond_json(200, result)
                return
            if path == "/" or path == "/index.html":
                self.respond(200, picker_page(runs_dir))
                return
            match = re.fullmatch(r"/run/([^/]+)", path)
            if not match or not NAME_PATTERN.fullmatch(match.group(1)):
                self.respond(404, "Not found")
                return
            work_dir = runs_dir / match.group(1)
            if not work_dir.is_dir():
                self.respond(404, "Run not found")
                return
            try:
                cached = pages.get(work_dir)
            except SystemExit as exc:
                message = html.escape(str(exc))
                page = ("<!doctype html><meta charset='utf-8'><title>Run unavailable</title>"
                        "<p>%s</p><p><a href='/'>Back to runs</a></p>" % message)
                self.respond(200, page)
            else:
                self.respond(200, cached["payload"], compressed=cached["gzip"])

        def do_POST(self):
            path = unquote(urlparse(self.path).path)
            match = re.fullmatch(r"/api/annotations/([^/]+)/([^/]+)", path)
            review_match = re.fullmatch(r'/api/review/([^/]+)/([^/]+)', path)
            if not match and not review_match:
                self.respond_json(404, {"error": "Not found."})
                return
            origin = self.headers.get("Origin")
            if origin and origin not in ("http://" + self.headers.get("Host", ""),
                                         "https://" + self.headers.get("Host", "")):
                self.respond_json(403, {"error": "Cross-origin annotation writes are not allowed."})
                return
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
                self.respond_json(415, {"error": "Use application/json."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 4 * 1024 * 1024:
                    self.respond_json(413, {"error": "Annotation request must be between 1 byte and 4 MiB."})
                    return
                payload = json.loads(self.rfile.read(length))
                if review_match:
                    if not isinstance(payload, dict) or set(payload) != {'id', 'turn', 'changes', 'expected_version'}:
                        raise ValueError('Send a turn, changes, and the saved decision version.')
                    if not isinstance(payload['id'], str) or type(payload['turn']) is not int or payload['turn'] < 1:
                        raise ValueError('Choose a valid conversation ID and turn.')
                    method, annotator_name = review_match.groups()
                    dataset = parse_qs(urlparse(self.path).query, keep_blank_values=True).get('dataset', [DEFAULT_DATASET])[0]
                    result_store.path(method, annotator_name, dataset)
                    cached = pages.get(runs_dir / runs_for_dataset(dataset, runs_dir)[method])
                    row = cached['rows'].get(payload['id'] + '#' + str(payload['turn']))
                    if row is None:
                        raise FileNotFoundError('Turn not found.')
                    saved_review = result_store.save(method, annotator_name, row,
                                                     payload['changes'], payload['expected_version'], dataset)
                else:
                    if not isinstance(payload, dict) or set(payload) != {"changes"}:
                        raise ValueError("Send a changes object.")
                    run, annotator_name = match.groups()
                    # Validate the destination before reading inputs or creating files.
                    store.path(run, annotator_name)
                    cached = pages.get(runs_dir / run)
                    numbers = {key: row['conversation_number'] for key, row in cached['rows'].items()}
                    store.patch(run, annotator_name, payload["changes"], cached["keys"], numbers)
            except ReviewConflict as exc:
                self.respond_json(409, {'error': str(exc), 'record': exc.record,
                                        'version': annotation_version(exc.record)})
            except FileNotFoundError:
                self.respond_json(404, {"error": "Run not found."})
            except (ValueError, UnicodeError) as exc:
                self.respond_json(400, {"error": str(exc)})
            except (OSError, RuntimeError, SystemExit) as exc:
                self.respond_json(500, {"error": str(exc)})
            else:
                self.respond_json(200, dict(saved=True, annotator=annotator_name, **saved_review)
                                  if review_match else {"saved": True, "annotator": annotator_name})

        def respond_json(self, status, data):
            payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
            compressed = gzip.compress(payload, compresslevel=3, mtime=0) if len(payload) > 1024 else None
            self.respond(status, payload, "application/json; charset=utf-8", compressed=compressed)

        def respond(self, status, body, content_type="text/html; charset=utf-8", compressed=None):
            payload = body.encode("utf-8") if isinstance(body, str) else body
            use_gzip = compressed is not None and accepts_gzip(self.headers.get("Accept-Encoding", ""))
            if use_gzip:
                payload = compressed
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if compressed is not None:
                self.send_header("Vary", "Accept-Encoding")
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args):
            print("[%s] %s" % (self.log_date_time_string(), fmt % args), flush=True)

    return Handler


class IPv6HTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def create_servers(host, port, handler):
    """Default to both loopback families on one port; never bind the LAN."""
    if host != 'localhost':
        server_type = IPv6HTTPServer if ':' in host else ThreadingHTTPServer
        return [server_type((host, port), handler)]
    servers = [ThreadingHTTPServer(('127.0.0.1', port), handler)]
    try:
        servers.append(IPv6HTTPServer(('::1', servers[0].server_port), handler))
    except OSError as exc:
        if exc.errno not in (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL, errno.EPROTONOSUPPORT):
            servers[0].server_close()
            raise
    return servers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs-dir", type=pathlib.Path, default=HERE.parent / "judge_run" / "runs")
    parser.add_argument("--results-dir", type=pathlib.Path, default=HERE.parent / "Annotate_result")
    parser.add_argument("--host", default="localhost", help="default: IPv4 and IPv6 loopback only")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    servers = create_servers(args.host, args.port, make_handler(args.runs_dir.resolve(), args.results_dir.resolve()))
    server = servers[0]
    display_host = '127.0.0.1' if args.host == 'localhost' else ('[' + args.host + ']' if ':' in args.host else args.host)
    url = "http://%s:%d/" % (display_host, server.server_port)
    print("RAG judge annotation: %s" % url, flush=True)
    if len(servers) > 1:
        print("Also accepting IPv6 loopback at http://[::1]:%d/" % server.server_port, flush=True)
    print("Press Ctrl+C to stop. Judge runs can continue in another terminal.", flush=True)
    threads = [threading.Thread(target=other.serve_forever, daemon=True) for other in servers[1:]]
    for thread in threads:
        thread.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping annotation server.")
    finally:
        for other in servers[1:]:
            other.shutdown()
        for thread in threads:
            thread.join()
        for current in servers:
            current.server_close()


if __name__ == "__main__":
    main()
