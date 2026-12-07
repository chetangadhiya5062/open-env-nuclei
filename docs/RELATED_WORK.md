# Related work and what may be new (first pass, 7 December 2026)

Five web searches. Papers 1-3 below were read in part; the others are known from search excerpts only. "Not found" does not
mean "does not exist". A proper literature review is needed before any claim of novelty in a paper.

| # | work | what it covers | difference from this project |
|---|---|---|---|
| 1 | [Model-Aware Data Cleaning for Tabular Foundation Models](https://arxiv.org/html/2604.25154) | PPO picks cleaning operators; compares seven rewards and reports that three collapse, some by doing nothing | Not an LLM policy; damage to correct cells is not measured |
| 2 | [Revisiting DAgger in the Era of LLM-Agents](https://arxiv.org/html/2605.12913v1) | DAgger- and AggreVaTe-style training of LLM coding agents | Cross-entropy on teacher actions, not GRPO scored by an expert continuation |
| 3 | [Specification Gaming ... in a Cleaning Gridworld](https://arxiv.org/html/2610.22152v1) | A DQN hides dirt instead of removing it; constrained-RL fix | Gridworld, not tables; not an LLM |
| 4 | [PivotRL](https://arxiv.org/pdf/2603.21383) | Turn-level rollouts from expert states | Not data cleaning; close to our GRPO prompt setup |
| 5 | [TabClean](https://arxiv.org/html/2606.25388) | LLM-written cleaning programs; counts changed clean cells as false positives and guards against them | No RL found; its guard is close in spirit to our preservation guard |
| 6 | [AutoDCWorkflow](https://arxiv.org/html/2412.06724v3) | Benchmark for LLM-generated cleaning workflows | No RL training found |
| 7 | [Cleaning or Recalling?](https://arxiv.org/pdf/2611.08106) | LLMs may recall clean values of public datasets | A risk for any test on Hospital, Beers or Rayyan |

**Already known, so not our contribution:** RL for data cleaning, rewards that collapse in data cleaning, reward
hacking in general, DAgger for LLM agents, and protecting clean cells.

**Possible contribution:** an LLM data-cleaning agent trained with RL on a schema-violation reward learns to
corrupt valid data; a per-action audit of the reward against a hidden grader measures this; and passing that audit is
not enough to train a better agent (one run so far).

**Missing evidence:** real dirty datasets with known clean versions, a damage metric (share of correct cells changed)
for every agent, more than one base model, and several training seeds per configuration.
