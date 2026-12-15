import json

import pytest

import fake_ollama
from phishbench import evaluate, llm, ollama
from phishbench.data import Email, mask_artifacts, split, subset


def mk(i, template, label, by="human", body="hello", **kw):
    return Email(id=i, template=template, label=label, written_by=by, entity=kw.get("entity", "seed"),
                 length=kw.get("length", "seed"), sender="a <a@b.c>", subject="s", body=body, urls=[], files=[])


def corpus(n=30):
    out, i = [], 0
    for t in range(1, n + 1):
        label = ["phishing", "spam", "valid"][t % 3]
        body = {"phishing": "verify your account password now", "spam": "free offer buy now",
                "valid": "see you at lunch tomorrow"}[label]
        out.append(mk(t, t, label, body=body))
        for k in range(6):
            i += 1
            out.append(mk(1000 + i, t, label, by="llm", body=body + f" variant {k}",
                          entity=["well_known", "fabricated"][k % 2], length=["short", "medium", "long"][k % 3]))
    return out


def test_split_keeps_templates_together_and_is_stratified():
    emails = corpus(60)
    sp = split(emails, test_share=0.3, llm_templates=12)
    assert not sp.train_templates & sp.test_templates
    assert sp.llm_templates <= sp.test_templates
    test = subset(emails, sp.test_templates)
    assert {e.template for e in test} == sp.test_templates
    assert len(test) == 7 * len(sp.test_templates)              # each original with all six rewrites
    labels = [next(e.label for e in emails if e.template == t) for t in sp.llm_templates]
    assert sorted(labels.count(c) for c in ("phishing", "spam", "valid")) == [4, 4, 4]


def test_text_is_cut_to_the_same_length_for_every_method():
    e = mk(1, 1, "valid", body="x" * 10_000)
    assert len(e.text()) == 1000


def test_mask_artifacts():
    assert mask_artifacts("Sent 2008 via http://a.b and https://c.d, 4096 bytes") == \
        "Sent <year> via url://a.b and url://c.d, 4096 bytes"


def test_parse_llm_replies():
    assert llm.parse('{"label": "phishing", "confidence": 90}') == ("phishing", 90.0)
    assert llm.parse('{"label": "SPAM", "confidence": 60}') == ("spam", 60.0)
    assert llm.parse("I think this is phishing.") == ("phishing", None)          # malformed reply
    assert llm.parse("no idea") == (None, None)
    assert llm.p_phishing("phishing", 90) == 0.9 and llm.p_phishing("valid", 90) == pytest.approx(0.05)


def test_few_shot_prompt_has_one_example_per_class():
    emails = corpus(30)
    shots = llm.examples(emails)
    assert sorted(e.label for e in shots) == ["phishing", "spam", "valid"]
    msgs = llm.messages(emails[0], shots)
    assert [m["role"] for m in msgs] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    assert json.loads(msgs[2]["content"])["label"] == shots[0].label


@pytest.fixture
def server(monkeypatch):
    srv, url = fake_ollama.start()
    monkeypatch.setattr(ollama, "HOST", url)
    yield
    srv.shutdown()


def test_llm_classify_caches_and_resumes(server, tmp_path):
    emails = corpus(9)
    rows = llm.classify("fake:1b", "zero-shot", emails, emails, tmp_path, log=lambda *a: None)
    assert len(rows) == len(emails) and all(r["pred"] in ("phishing", "spam", "valid") for r in rows)
    cache = next(tmp_path.glob("*.jsonl"))
    n = len(cache.read_text().splitlines())
    llm.classify("fake:1b", "zero-shot", emails, emails, tmp_path, log=lambda *a: None)   # all cached
    assert len(cache.read_text().splitlines()) == n


def test_embedding_classifier(server, tmp_path):
    emails = corpus(30)
    rows = llm.embedding_classifier("fake-embed", emails[:150], emails[150:], tmp_path, log=lambda *a: None)
    df = evaluate.frame(rows, emails)
    assert evaluate.scores(df)["accuracy"] > 0.9


def test_ollama_unreachable_gives_a_clear_message(monkeypatch):
    monkeypatch.setattr(ollama, "HOST", "http://127.0.0.1:9")
    with pytest.raises(ollama.OllamaError, match="Is the Ollama app running"):
        ollama.installed()


def test_scores_and_consistency():
    emails = corpus(3)
    rows = [{"id": e.id, "method": "m", "family": "llm", "pred": e.label if e.written_by == "human" else "valid",
             "p_phishing": 0.5, "ms": 10.0} for e in emails]
    df = evaluate.frame(rows, emails)
    s = evaluate.scores(df)
    assert s["emails"] == 21
    assert s["valid_flagged_as_phishing"] == 0
    c = evaluate.consistency(df).iloc[0]
    assert c["all_versions_right"] == pytest.approx(1 / 3)       # only the valid template is always right
    assert c["mixed"] == pytest.approx(2 / 3)


def test_a_hung_answer_is_retried_then_skipped(server, tmp_path, monkeypatch):
    real = ollama.chat
    monkeypatch.setattr(ollama, "chat", lambda m, msgs, schema, timeout=900: real(m, msgs, schema, timeout=0.3))
    emails = corpus(3)[:2]
    seen = []
    rows = llm.classify("slow:1b", "zero-shot", emails, emails, tmp_path, log=seen.append)
    assert [r["pred"] for r in rows] == ["unparsed", "unparsed"]
    assert any("retrying" in s for s in seen) and any("skipped" in s for s in seen)


def test_models_are_unloaded(server):
    fake_ollama.UNLOADED.clear()
    for m in ollama.loaded():
        ollama.unload(m)
    assert fake_ollama.UNLOADED == ["fake:1b"]
