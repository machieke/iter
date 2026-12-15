import json, os, runpy, threading, time
from pathlib import Path
from perception.atomspace import AtomSpace
from perception.atom_service import AtomServer
from perception.integrated_profile import publish_profile, load_profile
from perception.answer_transport import AnswerConsumer, native_view, _scope
from tools.semantic_atoms import run
from experiments.semantic.cycle16_common import configuration, assert_frozen
from experiments.semantic.cycle14_runtime import RUNTIME
from experiments.semantic.cycle4_corpus import save
from experiments.semantic.cycle8_corpus import sha

assert_frozen()
root = Path(".semantic/cycle-16/tool-transport-stress").resolve()
root.mkdir()
cfg = configuration(root)
save(root / "config.json", {k: v for k, v in cfg.items() if not k.startswith("_")})
os.environ["ITER_SEMANTIC_CONFIG"] = str(root / "config.json")
represented = runpy.run_path("tests/test_semantic_cycle16.py")["represented"]
receipts = []
with AtomSpace(root / "native", RUNTIME) as space:
    publish_profile(space, load_profile(cfg))
    represented(space, 80)
    with AtomServer(cfg["atom_socket"], space) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def collect(options):
            consumer = AnswerConsumer()
            pages = []
            began = time.monotonic()
            for _ in range(128):
                start = time.monotonic()
                text = run("answers", json.dumps(options))
                pages.append(
                    dict(
                        text=text,
                        characters=len(text),
                        seconds=time.monotonic() - start,
                    )
                )
                state = consumer.accept(text)
                if state == "CURRENT":
                    break
                options = dict(
                    options,
                    cursor=consumer.verification_cursor
                    if consumer.done
                    else consumer.next_cursor,
                    verify=consumer.done,
                )
            view = consumer.result()
            assert view == native_view(space, _scope(options))
            assert all(p["characters"] <= 5000 for p in pages)
            return dict(
                calls=len(pages),
                characters=sum(p["characters"] for p in pages),
                max_envelope=max(p["characters"] for p in pages),
                seconds=time.monotonic() - began,
                answers=len(view["manifest"]["answers"]),
                bindings=sum(r["kind"] == "binding" for r in view["records"].values()),
                lossless=True,
                pages=pages,
            )

        try:
            atoms = space.atoms()
            receipts.append(
                dict(mode="current", **collect(dict(conversation_id="transport")))
            )
            assert space.atoms() == atoms
            assert receipts[0]["bindings"] == 80 and receipts[0]["answers"] == 1
            options = dict(conversation_id="transport")
            first = json.loads(run("answers", json.dumps(options)))
            assert first["next_cursor"]
            support = space.atoms("Support")[0][1]
            space.apply("stress-withdraw", [], [["Active", support]])
            stale = json.loads(
                run("answers", json.dumps(dict(options, cursor=first["next_cursor"])))
            )
            assert stale["status"] == "STALE_CURSOR"
            receipts.append(dict(mode="current-after-withdrawal", **collect(options)))
            assert receipts[-1]["answers"] == 0
            receipts.append(
                dict(
                    mode="history-after-withdrawal",
                    **collect(dict(options, mode="history")),
                )
            )
            assert receipts[-1]["answers"] == 1
        finally:
            server.shutdown()
            thread.join()
save(root / "results.json", dict(status="PASS", receipts=receipts, stale=stale))
save(
    "docs/semantic-perception/cycle-16-transport-audit.json",
    dict(
        status="PASS",
        receipts=[{k: v for k, v in r.items() if k != "pages"} for r in receipts],
        stale_status=stale["status"],
        source="Actual tools.semantic_atoms.run, AtomServer and native state; controlled representation only, no automatic extraction claim; not an actual-main trial",
        budget="128 calls for representation stress; worker diagnostics 32; actual-main remains 16",
        audit_sha256=sha(__file__),
        private_receipt_sha256=sha(root / "results.json"),
    ),
)
