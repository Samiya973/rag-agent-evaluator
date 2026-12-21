<div align="center">

# 🔍 RAG Agent Evaluator

**I built a RAG agent over 24 research papers, then spent most of the project trying to catch it getting things wrong.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-0d9488)
![Groq](https://img.shields.io/badge/Groq-agent-F55036)
![Gemini](https://img.shields.io/badge/Gemini-independent%20judge-4285F4?logo=googlegemini&logoColor=white)

### [👉 Open the live demo](https://rag-agent-evaluator-k9rc2tpp3f5cq25rjrn3ea.streamlit.app)

[Findings](#-five-things-i-found) · [Results](#-the-numbers) · [How it works](#-how-it-works) · [A note about the model](#-a-note-about-the-model) · [Run it yourself](#-run-it-yourself) · [Debugging log](DEBUGGING_LOG.md)

</div>

---

## 💡 Why I built this

Most RAG demos show you a good answer and stop there. I wanted to know how often the answer is wrong, and why. So the agent is only half of this project. The other half is a hand-checked set of 40 questions, an independent judge, and a pile of notes on every place the pipeline broke.

The agent answers questions about 24 academic papers in four areas: avalanche detection from satellite images, EEG emotion recognition, meta-learning (MAML and friends), and predictive maintenance for aircraft engines.

<!--
Add three screenshots to a docs/ folder, then delete the comment markers around this block:

<table>
<tr>
<td width="33%"><img src="docs/ask-tab.png" alt="The Ask tab with an answer, confidence score and retrieved sources"><br><sub><b>Ask</b>: answer, confidence and the passages it used</sub></td>
<td width="33%"><img src="docs/evaluate-tab.png" alt="The Evaluate tab with metric cards and a category chart"><br><sub><b>Evaluate</b>: the real numbers</sub></td>
<td width="33%"><img src="docs/findings-tab.png" alt="The Findings tab with five finding cards"><br><sub><b>Findings</b>: what went wrong, and why</sub></td>
</tr>
</table>
-->

---

## 📊 The numbers

Baseline run on the 32 answerable questions. The agent for this run was **Llama 3.3 70B** (see [the note about the model](#-a-note-about-the-model)).

| Metric | Result | In plain words |
|---|:---:|---|
| Retrieval precision@5 | **0.537** | About half of the five chunks it fetches are actually relevant |
| Hit@5 | **0.844** | In 84% of questions, at least one relevant chunk is in the top five |
| Faithfulness | **0.725** | How well the answer is supported by what was retrieved (scored by Gemini) |
| Correctness | **0.506** | How close the answer is to the reference answer (scored by Gemini) |
| Citation accuracy | **90.6%** | How often it cites one of the papers that really holds the answer |
| p95 latency | **about 19.5 s** | Slow, because the agent makes several model calls per question |

The eval set has 40 questions: 32 that the papers can answer (26 about a single paper and 6 that need information from two papers) and 8 that they cannot, to see whether the agent says "I don't know" or makes something up.

---

## 🔬 Five things I found

Each of these came from looking at actual failures, not from the averages above.

<details>
<summary><b>1. The right paper, the wrong sentence</b></summary>
<br>

For *"What is the F1 score of the FSVM model with YCbCr colour space?"*, retrieval pulled four of five chunks from the correct paper. None of them was the sentence with the answer (**0.87**). The agent grabbed an adjacent sentence about a different kernel variant and answered **0.80**, and rated its own confidence at 1.0. Gemini, the independent judge, gave that answer a faithfulness of 0.0.

This one case taught me more than the averages did, because it shows that "retrieved the right paper" and "found the right fact" are different things.
</details>

<details>
<summary><b>2. A model judging itself is too kind</b></summary>
<br>

I re-judged 10 answers with Groq, the same model family as the agent, instead of Gemini. Faithfulness went up by **+0.220** on average. Correctness only moved by +0.040, probably because correctness is checked against a reference answer, which gives the judge something solid to compare with, while faithfulness is more a matter of opinion.

This is why the judge in this project is a different model from the agent. The sample is only 10 answers, so I treat this as a strong hint and not a proven number.
</details>

<details>
<summary><b>3. Self-rated confidence can't tell a hallucination from an honest "I don't know"</b></summary>
<br>

I asked the agent to rate its own confidence, then compared that with the judge's faithfulness across all 40 questions. A real hallucination and several correct refusals on unanswerable questions all landed on exactly 0.0. The scores also clustered at 0, 0.2, 0.5, 0.8 and 1.0, so they behave like a handful of labels and not like probabilities.

I did not turn this into a "refuse when unsure" rule. It is in the project as a negative result.
</details>

<details>
<summary><b>4. Perfect retrieval, worst answers</b></summary>
<br>

The avalanche category scored **hit@5 = 1.0** and **citation accuracy = 1.0**, so the agent always found and cited the right paper. Its correctness was **0.167**, the lowest of any category. The dense embeddings were ranking the sentence next to a table below several nearby sentences that discuss similar but different numbers, so the agent confidently quoted the wrong one while citing the right paper.
</details>

<details>
<summary><b>5. A fix that works on one case, and I'm saying so</b></summary>
<br>

I built a hybrid retriever that combines the dense search with BM25 keyword search using Reciprocal Rank Fusion. On the exact case from finding 1, the missing chunk came back at rank 5 and the agent then answered **0.87**, correctly.

I have not plugged it into the whole pipeline or re-run all 32 questions. So this is a fix that is verified on one question, and I don't claim a pipeline-wide improvement.
</details>

---

## ⚙️ How it works

```mermaid
flowchart LR
    Q["Question"] --> A["Groq agent<br/>tool calling"]
    A -->|"retrieve_chunks"| R["ChromaDB<br/>MiniLM embeddings"]
    R --> A
    A --> ANS["Answer with citations"]
    ANS --> C["Self-rated confidence"]
    ANS --> J["Gemini judge<br/>faithfulness and correctness"]
    R --> M["Retrieval metrics<br/>precision@5 and hit@5"]
```

- **The agent** is a tool-calling loop on Groq. It has one tool, `retrieve_chunks`, and the system prompt tells it to never answer from memory and to cite the paper and section for every claim. It gets at most three rounds of tool calls, and it retries when the model produces a malformed tool call.
- **The corpus** was split into section-aware chunks of up to 140 words with 40 words of overlap, about 1,800 chunks in total, embedded with `all-MiniLM-L6-v2` and stored in ChromaDB.
- **Retrieval precision is measured on the retriever by itself**, not on the agent's citations. That was a deliberate choice. If I had measured it from citations, a retrieval failure and a generation failure would look the same, and I would never have found finding 4.
- **The judge** is Gemini, a different model from the agent, for the reason in finding 2.
- **The demo** has three tabs (Ask, Evaluate, Findings), saves answers to a disk cache, and limits each visitor to 5 live questions so one person cannot use up the shared quota.

---

## 🧭 A note about the model

This project was built and measured with **Llama 3.3 70B** on Groq. Groq shut that model down on 16 August 2026, so the live demo now answers new questions with **`openai/gpt-oss-120b`**, which is the replacement Groq recommends.

What that means for the results:

- The numbers and findings above belong to Llama 3.3 70B. I have not re-measured them with the new model, so I don't claim they still hold.
- Retrieval precision and hit@5 do not depend on the language model, because they only measure the retriever.
- Faithfulness, correctness and citation accuracy would have to be measured again. That is the first item under [what I would do next](#-what-i-would-do-next).
- The four suggested questions in the demo are answered from saved answers from the original Llama run, which sit in `demo_cache/`. I kept them on purpose, because finding 1 is about a specific wrong answer, and a different model might have answered that question differently.
- Every answer in the demo says which model produced it.

The full story of how I found this out is in [episode 11 of the debugging log](DEBUGGING_LOG.md).

---

## 🚀 Run it yourself

You need Python 3.11 and two free API keys, one from [Groq](https://console.groq.com) and one from [Google AI Studio](https://aistudio.google.com).

```powershell
git clone https://github.com/Samiya973/rag-agent-evaluator.git
cd rag-agent-evaluator
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a file called `.env` in the project folder:

```
GROQ_API_KEY=your-groq-key
GEMINI_API_KEY=your-gemini-key
```

Then pick what you want to do:

```powershell
streamlit run app.py        # the web demo
python -m src.agent         # chat with the agent in the terminal
pytest test_eval.py -s      # run the evaluation
```

To use a different Groq model, set `GROQ_MODEL` in your `.env`. The default is `openai/gpt-oss-120b`.

The papers themselves are not in this repository, because they are other people's work. The ChromaDB index is included, so the app runs without them.

<details>
<summary><b>Project layout</b></summary>

```
app.py                       the Streamlit app (Ask, Evaluate, Findings)
test_eval.py                 the evaluation harness
src/
  agent.py                   the tool-calling agent
  confidence.py              self-rated confidence
  cache.py                   disk cache for model calls
  config.py                  model names, in one place
analysis/
  bias_check.py              same-model vs independent judge experiment
scripts/
  generate_eval_candidates.py
  export_demo_cache.py
demo_cache/                  saved answers for the four suggested questions
data/processed/chroma_db/    the vector index
eval_set.json                the 40 questions
eval_report.json             results of the baseline run
DEBUGGING_LOG.md             11 things that went wrong, and what I did about them
```
</details>

---

## ⚠️ Limits, stated plainly

- **Small evaluation.** 32 answerable questions is enough to find failures and compare changes. It is not enough to call this a benchmark.
- **An AI is the judge.** Gemini scores faithfulness and correctness, and a judge can be wrong. I used a different model from the agent to reduce that bias, not to remove it.
- **The judge-bias result uses 10 answers.**
- **The hybrid retriever is not part of the main pipeline yet.**
- **Results belong to Llama 3.3 70B**, as explained above.
- **The "Try Your Own PDF" box in the demo is experimental.** It uses simple text extraction and keeps everything in memory. It is not what the evaluation measures.

---

## 🔭 What I would do next

- [ ] Re-run the full evaluation with `gpt-oss-120b` and compare it with the Llama results
- [ ] Put the hybrid retriever into the main pipeline and re-run all 32 questions
- [ ] Grow the eval set and add a second judge
- [ ] Rebuild the index with table-aware chunking, which is the likely cure for finding 4

---

<div align="center">

Built by **Samiya Kamal** · [GitHub](https://github.com/Samiya973) · [Debugging log](DEBUGGING_LOG.md)

</div>