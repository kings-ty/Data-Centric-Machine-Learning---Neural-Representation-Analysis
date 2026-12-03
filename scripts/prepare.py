"""Restore verified annotation manifests and build read-only analysis inputs."""
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def index_manifest(source, target, classes):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent) as temp:
        db = sqlite3.connect(temp.name)
        try:
            db.executescript("""
                CREATE TABLE classes(position INTEGER PRIMARY KEY, class_id TEXT UNIQUE, name TEXT);
                CREATE TABLE images(split TEXT, id TEXT, PRIMARY KEY(split,id));
                CREATE TABLE labels(split TEXT,id TEXT,class_id TEXT,value INTEGER,PRIMARY KEY(split,id,class_id));
            """)
            db.executemany('INSERT INTO classes VALUES(?,?,?)',
                           [(i,c['id'],c['name']) for i,c in enumerate(classes)])
            with source.open() as f:
                for line in f:
                    r = json.loads(line)
                    db.execute('INSERT INTO images VALUES(?,?)', (r['split'],r['id']))
                    db.executemany('INSERT INTO labels VALUES(?,?,?,?)', [
                        (r['split'], r['id'], c['id'], y) for c, y, m in
                        zip(classes,r['values'],r['mask'],strict=True) if m])
            db.commit()
            with sqlite3.connect(target) as output:
                db.backup(output)
        finally:
            db.close()


def main():
    for pack in json.loads((ROOT/'cohorts/index.json').read_text()):
        data = gzip.decompress((ROOT/pack['file']).read_bytes())
        assert hashlib.sha256(data).hexdigest() == pack['sha256']
        dest = ROOT/pack['destination']
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            assert dest.read_bytes() == data, f'Conflicting existing manifest: {dest}'
        else:
            dest.write_bytes(data)
    classes = json.loads((ROOT/'manifests/selection.json').read_text())['classes']
    for source, db in [('expansion50k/combined_valid_train_150k.jsonl','expansion50k/index_150k_18classes.sqlite'),
                       ('manifests/official_validation.jsonl','reports/official_validation_18classes.sqlite')]:
        index_manifest(ROOT/source, ROOT/db, classes)
    print('Annotation manifests and indexes ready.')


if __name__ == '__main__':
    main()
