import sys

if __name__ == "__main__":
    if sys.argv[1:] == ["--packaging-smoke"]:
        import os
        import tempfile
        import urllib.request
        from pathlib import Path

        with tempfile.TemporaryDirectory(prefix="fotoatlas-smoke-") as directory:
            os.environ["VISUAL_ATLAS_CONFIG_DIR"] = directory
            from visual_atlas.config import ConfigStore
            from visual_atlas.desktop import _serve
            from visual_atlas.embeddings.builtin import BuiltinColorEmbedder

            store = ConfigStore()
            store.config.storage_path = str(Path(directory) / "data")
            store.save()
            assert ConfigStore().config.storage_path == store.config.storage_path
            assert len(BuiltinColorEmbedder().shared_cache_identity()["model_hash"]) == 64
            server, url = _serve()
            try:
                for path, expected in (("/", b"Fotoatlas"), ("/api/state", b"configured")):
                    with urllib.request.urlopen(url + path, timeout=5) as response:
                        assert expected.lower() in response.read().lower()
            finally:
                server.should_exit = True
    else:
        from visual_atlas.desktop import main

        main()
