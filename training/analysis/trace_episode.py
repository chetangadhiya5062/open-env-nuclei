"""Print the action sequence of an LLM agent (base model + optional adapter) on one environment episode.

python -m training.analysis.trace_episode --adapter training/runs/grpo/q15-grpo-base-long/adapter --task hard-clean --seed 0
"""

import argparse

from training.evaluate_llm import LocalChatClient, load_model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--task", default="hard-clean")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from agents import LLMAgent, LocalEnv, run_episode

    model, tok, _ = load_model({"model": {"name": a.model}, "adapter": a.adapter, "device": "auto"})
    client = LocalChatClient(model, tok, 128)
    replies = []
    orig = client.create

    def create(*args, **kw):
        r = orig(*args, **kw)
        replies.append(r.choices[0].message.content.strip())
        return r

    client.create = create
    res = run_episode(LLMAgent(client=client, model="trace", max_retries=2, api_retries=0), LocalEnv(), a.task, a.seed)
    for i, r in enumerate(replies):
        print(f"{i:02d} {r}")
    print(res.as_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
