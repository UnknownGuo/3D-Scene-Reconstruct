#!/usr/bin/env python3
"""Discover CC0 catalogs and cache a byte-verified local copy for replay."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

API = 'https://api.polyhaven.com'
AGENT = '3D-Reconstruction Facility Asset Importer (academic research)'
LICENSE = 'CC0-1.0'
LICENSE_URL = 'https://polyhaven.com/license'
TERMS_URL = 'https://polyhaven.com/our-api'


def query(path):
    req = Request(API + path, headers={'User-Agent': AGENT})
    with urlopen(req, timeout=30) as response:
        return json.load(response)


def verify_bytes(path, record):
    digest = hashlib.sha256()
    source_check = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open('rb') as stream:
        while chunk := stream.read(2 ** 20):
            size += len(chunk)
            digest.update(chunk)
            source_check.update(chunk)
    if size != record['size'] or source_check.hexdigest() != record['md5']:
        raise ValueError(f'Download differs from the provider metadata for {path.name}')
    result = digest.hexdigest()
    if record.get('sha256', result) != result:
        raise ValueError(f'Local content differs from the lock for {path.name}')
    return result


def safe_path(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Unsafe package path {name!r}')
    return path


def files(main):
    yield PurePosixPath(urlsplit(main['url']).path).name, main
    for filename, data in sorted(main.get('include', {}).items()):
        yield filename, data


def load_cache(folder):
    record = json.loads((folder / 'asset-lock.json').read_text())
    for filename, desc in record['files'].items():
        verify_bytes(folder / safe_path(filename), desc)
    return record


def download(identifier, folder, asset_format, resolution, allow_online):
    if re.fullmatch(r'[a-z0-9_]+', identifier) is None:
        raise ValueError(f'Invalid Poly Haven asset ID {identifier}')
    if asset_format not in {'gltf', 'blend'}:
        raise ValueError('Unsupported asset format')
    target = folder / identifier / asset_format / resolution
    if target.exists():
        return load_cache(target)
    if not allow_online:
        raise FileNotFoundError(f'Asset cache is absent at {target}')
    info = query('/info/' + identifier)
    raw = query('/files/' + identifier)[asset_format][resolution][asset_format]
    record = dict(provider='Poly Haven', id=identifier, page='https://polyhaven.com/a/' + identifier,
                  license=LICENSE, license_url=LICENSE_URL, terms_url=TERMS_URL,
                  format=asset_format, resolution=resolution,
                  title=info.get('name', identifier), categories=info.get('categories', []),
                  tags=info.get('tags', []), authors=info.get('authors', {}), files={})
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='download-', dir=target.parent) as work:
        work = Path(work)
        for name, desc in files(raw):
            path = work / safe_path(name)
            url = desc['url']
            endpoint = urlsplit(url)
            if endpoint.scheme != 'https' or endpoint.hostname != 'dl.polyhaven.org':
                raise ValueError(f'Unexpected Poly Haven download endpoint {endpoint.hostname}')
            path.parent.mkdir(parents=True, exist_ok=True)
            req = Request(url, headers={'User-Agent': AGENT})
            with urlopen(req, timeout=120) as response, path.open('wb') as stream:
                shutil.copyfileobj(response, stream, 2 ** 20)
            record['files'][name] = {**{k: desc[k] for k in ('url', 'size', 'md5')},
                                     'sha256': verify_bytes(path, desc)}
        record['entry'] = next(iter(record['files']))
        (work / 'asset-lock.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
        try:
            work.rename(target)
        except FileExistsError:
            return load_cache(target)
    return load_cache(target)


def search(keywords, category, limit):
    items = query('/assets?' + urlencode({'t': 'models', **({'c': category} if category else {})}))
    terms = re.findall(r'[\w]+', keywords.lower())
    matches = []
    for identifier, entry in items.items():
        name_tokens = set(re.findall(r'[a-z0-9]+', entry.get('name', identifier).lower()))
        all_tokens = set(re.findall(r'[a-z0-9]+', ' '.join([
            identifier.replace('_', ' '), entry.get('name', ''),
            *entry.get('tags', []), *entry.get('categories', [])
        ]).lower()))
        if all(term in all_tokens for term in terms):
            score = sum(term in name_tokens for term in terms)
            matches.append((-score, identifier, entry))
    return [dict(id=identifier, title=entry.get('name', identifier),
                 categories=entry.get('categories', []), provider='Poly Haven', license=LICENSE,
                 page='https://polyhaven.com/a/' + identifier)
            for _, identifier, entry in sorted(matches)[:limit]]


def resolve(keywords, cache, asset_format, resolution, allow_online, limit):
    terms = re.findall(r'[\w]+', keywords.lower())
    if not terms or not 1 <= limit <= 5:
        raise ValueError('Provide search terms and request between one and five fixture candidates')
    local = []
    for path in sorted(cache.glob(f'*/{asset_format}/{resolution}/asset-lock.json')):
        header = json.loads(path.read_text())
        tokens = re.findall(r'[a-z0-9]+', ' '.join([
            header['id'].replace('_', ' '), header['title'],
            *header.get('categories', []), *header.get('tags', [])
        ]).lower())
        if all(term in tokens for term in terms):
            local.append(load_cache(path.parent))
    if local or not allow_online:
        return local[:limit]
    selected = []
    # Search modestly for viable downloads. Geometric acceptance and scene placement are separate.
    for descriptor in search(keywords, '', limit * 2):
        try:
            selected.append(download(descriptor['id'], cache, asset_format, resolution, True))
        except KeyError:
            continue
        if len(selected) >= limit:
            break
    return selected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    verbs = cli.add_subparsers(dest='action', required=True)
    lookup = verbs.add_parser('search')
    lookup.add_argument('keywords')
    lookup.add_argument('--category', default='')
    lookup.add_argument('--limit', default=12, type=int)
    fetch = verbs.add_parser('fetch')
    fetch.add_argument('id')
    shortlist = verbs.add_parser('resolve')
    shortlist.add_argument('keywords')
    shortlist.add_argument('--limit', default=3, type=int)
    for command in (fetch, shortlist):
        command.add_argument('--cache', type=Path, default=Path(__file__).resolve().parent / 'cache')
        command.add_argument('--format', choices=['gltf', 'blend'], default='gltf')
        command.add_argument('--resolution', choices=['1k', '2k', '4k'], default='1k')
        command.add_argument('--offline', action='store_true')
    args = cli.parse_args()
    if args.action == 'search':
        result = search(args.keywords, args.category, args.limit)
    elif args.action == 'resolve':
        result = resolve(args.keywords, args.cache, args.format, args.resolution, not args.offline, args.limit)
    else:
        result = download(args.id, args.cache, args.format, args.resolution, not args.offline)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
