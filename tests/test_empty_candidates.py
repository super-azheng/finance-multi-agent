"""找线空候选：先重试该步；重试耗尽但前面有候选时不整任务失败。"""
import json
from finance_agent.roles import finder_turn

class FakeRunner:
    def __init__(self, outputs): self.outputs=list(outputs); self.calls=0
    def run(self, role, task, on_token=None):
        self.calls+=1
        return self.outputs.pop(0)

def test_empty_candidates_retried_then_ok():
    r=FakeRunner([json.dumps({"response":"认输","candidates":[]}),
                  json.dumps({"response":"","candidates":[{"line":"新线"}]})])
    out=finder_turn(r,"问题",[],[])
    assert r.calls==2 and out["candidates"][0]["line"]=="新线"

def test_empty_candidates_exhausts():
    r=FakeRunner([json.dumps({"response":"","candidates":[]})]*3)
    try:
        finder_turn(r,"问题",[],[]); assert False
    except ValueError as e:
        assert "candidates" in str(e) and r.calls==3
