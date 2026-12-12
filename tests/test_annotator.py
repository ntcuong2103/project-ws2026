"""Review app integration tests, with isolated processes and synthetic data."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def review_data(tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "original"
    (images / "volume").mkdir(parents=True)
    (labels / "volume").mkdir(parents=True)
    Image.new("RGB", (100, 80), "white").save(images / "volume" / "page.jpg")
    original = "明 0.5 0.5 0.2 0.2 0.75 17\n 0.2 0.2 0.1 0.1 0.0 18\n"
    (labels / "volume" / "page.txt").write_text(original, encoding="utf-8")
    env = os.environ.copy()
    env.update(
        ANNOTATOR_IMAGE_ROOT=str(images),
        ANNOTATOR_LABELS_ROOT=str(labels),
        ANNOTATOR_LABELS_EDITED_ROOT=str(tmp_path / "edited"),
    )
    return env, original


def run_python(code, env):
    return subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=30,
    )


@pytest.mark.parametrize("failure", ["missing", "images", "labels", "same", "inside", "ancestor", "output-file", "shared"])
def test_review_configuration_rejects_invalid_paths(review_data, tmp_path, failure):
    env, original = review_data
    if failure == "missing":
        del env["ANNOTATOR_IMAGE_ROOT"]
    elif failure in ("images", "labels"):
        env[f"ANNOTATOR_{'IMAGE' if failure == 'images' else 'LABELS'}_ROOT"] = str(tmp_path / "absent")
    elif failure == "same":
        env["ANNOTATOR_LABELS_EDITED_ROOT"] = env["ANNOTATOR_LABELS_ROOT"]
    elif failure == "inside":
        env["ANNOTATOR_LABELS_EDITED_ROOT"] = str(Path(env["ANNOTATOR_IMAGE_ROOT"]) / "edited")
    elif failure == "ancestor":
        env["ANNOTATOR_LABELS_EDITED_ROOT"] = str(tmp_path)
    elif failure == "output-file":
        out = tmp_path / "file"
        out.write_text("not a directory")
        env["ANNOTATOR_LABELS_EDITED_ROOT"] = str(out)
    else:
        env["ANNOTATOR_LABELS_EDITED_ROOT"] = "/data/shared/project2026/forbidden-review-output"
    result = run_python("import annotator.backend.settings", env)
    assert result.returncode != 0
    assert "RuntimeError" in result.stderr
    assert (tmp_path / "original/volume/page.txt").read_text(encoding="utf-8") == original
    assert not (tmp_path / "edited").exists()


def test_review_api_preserves_originals_and_reloads_edits(review_data):
    for dependency in ("fastapi", "pandas", "imagesize", "httpx"):
        if importlib.util.find_spec(dependency) is None:
            pytest.skip("Install the annotator extra and dev dependencies to test the review API")
    env, original = review_data
    result = run_python('''
from fastapi.testclient import TestClient
from annotator.backend.main import app
from annotator.backend import settings
from annotator.backend.labels import parse_label_file

with TestClient(app) as client:
    assert client.get('/api/volumes').json()[0]['volume'] == 'volume'
    assert client.get('/api/volumes/volume/pages').json()[0]['page'] == 'page'
    page = client.get('/api/pages/volume/page').json()
    assert page['image_width'] == 100 and page['image_height'] == 80
    assert page['boxes'][1]['character'] == ''
    assert client.get(page['image_url']).headers['content-type'] == 'image/jpeg'
    crop = client.get('/api/crops/volume/page/17')
    assert crop.status_code == 200 and crop.headers['content-type'] == 'image/jpeg'
    assert client.get('/api/crops?character=明').json()['total'] == 1
    assert client.get('/api/crops?selection_flag=0').json()['total'] == 1
    assert client.get('/api/crops/volume/page/999').status_code == 404
    assert client.get('/api/pages/volume/missing').status_code == 404
    url = '/api/pages/volume/page/boxes/17'
    assert client.patch(url, json={}).status_code == 400
    assert client.patch(url, json={'selection_flag': 2}).status_code == 400
    assert client.patch(url, json={'character': 'two words'}).status_code == 400
    response = client.patch(url, json={'character': '林', 'selection_flag': 1})
    assert response.status_code == 200, response.text
    assert response.json()['character'] == '林'
    assert client.get('/api/crops?character=林').json()['total'] == 1
    assert client.get('/api/pages/volume/page').json()['edited'] is True
    edited = parse_label_file(settings.LABELS_EDITED_ROOT / 'volume/page.txt')
    assert len(edited) == 2 and edited[1].character == ''
    assert edited[0].box_id == 17 and edited[0].selection_flag == 1
    assert not list(settings.LABELS_EDITED_ROOT.rglob('*.tmp'))
    if settings.FRONTEND_DIST.exists():
        assert '<div id="root">' in client.get('/').text
        assert client.get('/page/volume/page').text == client.get('/').text
        assert client.get('/gallery').text == client.get('/').text
        asset = next((settings.FRONTEND_DIST / 'assets').glob('*.js'))
        assert client.get('/assets/' + asset.name).status_code == 200
''', env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (Path(env["ANNOTATOR_LABELS_ROOT"]) / "volume/page.txt").read_text(encoding="utf-8") == original
    # A fresh process constructs a new index, as on an actual server restart.
    result = run_python('''
from fastapi.testclient import TestClient
from annotator.backend.main import app
with TestClient(app) as client:
    page = client.get('/api/pages/volume/page').json()
    assert page['edited'] is True
    assert page['boxes'][0]['character'] == '林'
    assert page['boxes'][0]['selection_flag'] == 1
''', env)
    assert result.returncode == 0, result.stdout + result.stderr


def test_bundled_demo_is_reviewable_and_never_overwritten(tmp_path):
    output = tmp_path / "demo workspace"
    env = os.environ.copy()
    result = subprocess.run(
        [sys.executable, "-m", "annotator.demo", "--output", str(output)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "ANNOTATOR_IMAGE_ROOT=" in result.stdout
    assert "明 林 字" in result.stdout
    image = output / "images/demo/page-01.jpg"
    with Image.open(image) as page:
        assert page.size == (600, 800)
        # The example contains rendered characters, not a blank placeholder.
        assert page.convert("L").getextrema()[0] < 50
    labels = output / "original/demo/page-01.txt"
    original = labels.read_bytes()
    edited = output / "edited/demo/page-01.txt"
    edited.parent.mkdir(parents=True)
    edited.write_text("saved review", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "annotator.demo", "--output", str(output)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    assert labels.read_bytes() == original
    assert edited.read_text(encoding="utf-8") == "saved review"


def test_missing_frontend_explains_how_to_build(review_data):
    for dependency in ("fastapi", "pandas", "imagesize", "httpx"):
        if importlib.util.find_spec(dependency) is None:
            pytest.skip("Install the annotator extra and dev dependencies to test the review API")
    env, _ = review_data
    result = run_python('''
from pathlib import Path
from fastapi.testclient import TestClient
from annotator.backend import settings
settings.FRONTEND_DIST = settings.LABELS_EDITED_ROOT / 'not-built'
from annotator.backend.main import app
with TestClient(app) as client:
    response = client.get('/')
    assert response.status_code == 503
    assert 'npm run build' in response.text
    assert 'restart the backend' in response.text
    assert client.get('/api/volumes').status_code == 200
''', env)
    assert result.returncode == 0, result.stdout + result.stderr
