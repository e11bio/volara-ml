window.BENCHMARK_DATA = {
  "lastUpdate": 1797437992638,
  "repoUrl": "https://github.com/e11bio/volara-ml",
  "entries": {
    "volara-ml": [
      {
        "commit": {
          "author": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "id": "82aa2b7292830227cdc9f91c8d8b7e9e46bbc657",
          "message": "Bump version to 1.3.0\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-11T22:57:48Z",
          "url": "https://github.com/e11bio/volara-ml/commit/82aa2b7292830227cdc9f91c8d8b7e9e46bbc657"
        },
        "date": 1794438121258,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara_ml.models, volara_ml.blockwise (cold)",
            "value": 5048.484,
            "range": "± 1051.333",
            "unit": "ms",
            "extra": "interpreter startup 13.4 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 19.599,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "153733920c7f327153c4eed451bd6b4ac02c00aa",
          "message": "Merge pull request #9 from e11bio/ship-py-typed\n\nShip the PEP 561 py.typed marker",
          "timestamp": "2026-11-13T18:58:15Z",
          "url": "https://github.com/e11bio/volara-ml/commit/153733920c7f327153c4eed451bd6b4ac02c00aa"
        },
        "date": 1794596441828,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara_ml.models, volara_ml.blockwise (cold)",
            "value": 3850.088,
            "range": "± 789.283",
            "unit": "ms",
            "extra": "interpreter startup 9.8 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 15.186,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c51c11f00ed58bc37ed94a56aaad67f4969c39d0",
          "message": "Merge pull request #10 from e11bio/fix/uv-ty-standard\n\nTest on CPython 3.14, README matches CI, ty fails on warnings",
          "timestamp": "2026-11-16T19:38:23Z",
          "url": "https://github.com/e11bio/volara-ml/commit/c51c11f00ed58bc37ed94a56aaad67f4969c39d0"
        },
        "date": 1794858043836,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara_ml.models, volara_ml.blockwise (cold)",
            "value": 3312.887,
            "range": "± 660.804",
            "unit": "ms",
            "extra": "interpreter startup 8.2 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 12.623,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "aac427196f7b4af74b97b4d8ad2a54729194e303",
          "message": "Merge pull request #13 from e11bio/tests/quality\n\nTests: specification-style rewrite, first Predict test; fix torch example",
          "timestamp": "2026-11-25T16:13:52Z",
          "url": "https://github.com/e11bio/volara-ml/commit/aac427196f7b4af74b97b4d8ad2a54729194e303"
        },
        "date": 1795623379763,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara_ml.models, volara_ml.blockwise (cold)",
            "value": 4037.688,
            "range": "± 113.564",
            "unit": "ms",
            "extra": "interpreter startup 9.0 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 20.065,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "dab3605c10e5f1185360dcb703ef721a2a2abbb7",
          "message": "Merge pull request #16 from e11bio/claude/project-thread-ti8rti\n\nduet/1on1s-thread: Predict: run several models on one shared block",
          "timestamp": "2026-12-16T14:45:57Z",
          "url": "https://github.com/e11bio/volara-ml/commit/dab3605c10e5f1185360dcb703ef721a2a2abbb7"
        },
        "date": 1797432524930,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara_ml.models, volara_ml.blockwise (cold)",
            "value": 3724.622,
            "range": "± 88.05",
            "unit": "ms",
            "extra": "interpreter startup 10.7 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 24.626,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "8b8da877a5c46e37d6f3229f2a16fa1e351560b4",
          "message": "Merge pull request #15 from e11bio/predict-uses-gpu\n\nPredict: have daisy measure the GPU when the model would be given one",
          "timestamp": "2026-12-16T16:10:03Z",
          "url": "https://github.com/e11bio/volara-ml/commit/8b8da877a5c46e37d6f3229f2a16fa1e351560b4"
        },
        "date": 1797437557381,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara_ml.models, volara_ml.blockwise (cold)",
            "value": 3875.785,
            "range": "± 75.996",
            "unit": "ms",
            "extra": "interpreter startup 10.0 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 23.143,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "92bc24512c1260369b2f7f797d1de50539faa33a",
          "message": "Merge pull request #17 from e11bio/release-1.4.0\n\nRelease 1.4.0",
          "timestamp": "2026-12-16T16:17:22Z",
          "url": "https://github.com/e11bio/volara-ml/commit/92bc24512c1260369b2f7f797d1de50539faa33a"
        },
        "date": 1797437990796,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara_ml.models, volara_ml.blockwise (cold)",
            "value": 4182.602,
            "range": "± 42.256",
            "unit": "ms",
            "extra": "interpreter startup 11.7 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 25.419,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      }
    ]
  }
}