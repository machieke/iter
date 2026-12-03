"""Resume bounded encoder jobs sequentially; never reset their absolute clocks."""

import json
import os
import signal
import time
from pathlib import Path

from .cycle4_corpus import save
from .cycle7_resources import start_stamp


def run(root=".semantic/cycle-7"):
    root = Path(root)
    path = root / "neural-scheduling-events.json"
    audit = json.loads(path.read_text())
    waiting = ["learned-generative-full", "native-qwen", "native-bge"]

    def resume(name):
        value = json.loads((root / "jobs" / (name + ".json")).read_text())
        if (
            value["status"] == "RUNNING"
            and start_stamp(value["pid"]) == value["start_stamp"]
        ):
            os.killpg(value["pid"], signal.SIGCONT)
            audit["events"].append(
                dict(name=name, pid=value["pid"], signal="SIGCONT", epoch=time.time())
            )
            save(path, audit)

    try:
        for name in ["native-mixedbread"] + waiting:
            if name != "native-mixedbread":
                resume(name)
            while True:
                value = json.loads((root / "jobs" / (name + ".json")).read_text())
                if value["status"] != "RUNNING":
                    break
                time.sleep(5)
            if value["status"] != "COMPLETED":
                raise RuntimeError("Prerequisite neural job failed: " + name)
    finally:
        for name in waiting:
            resume(name)


if __name__ == "__main__":
    run()
