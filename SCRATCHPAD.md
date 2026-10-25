# Scratchpad for project

## Submodules
- Update submodules: `git submodule update --init --recursive`

## Report
- Official Neurips template picked
- Compile report: `pdflatex report.tex`

## Resources
Start with ShinkaEvolve, then Evox, then finally SkyDiscover

### Openevolve
- [HuggingFace blog on Openevolve](https://huggingface.co/blog/codelion/openevolve)

Two phase approach:
1. Initial exploration:
focus on different fundamental approaches

2. Breaking plateau
focus on radical innovations
increase islands, population size, Updated system prompt to suggest optimization techniques
reduce exploitation ratio

Crucial factor of OpenEvolve success:
- Low latency is essential - We need many generations, so fast inference is crucial
- Model diversity helps - Different models have different strengths
- Best combination: Gemini-Flash-2.0-lite + Gemini-Flash-2.0 for most tasks
- Cerebras AI's API provided the fastest inference speeds
- For circle packing: Gemini-Flash-2.0 + Claude-Sonnet-3.7 worked best
Using a faster model for most generations with occasional calls to a more powerful model provides the best results.

---
### FunSearch
Ingredients:
- Best shot prompting
- Program in the form of a skeleton, evolving only critical program logic
- Island based evolutionary method
- scale it asynchronously

How it is different from other methods. It produces programs generating solution, rather than producing solutions directly.

The input to FunSearch is a specification of the problem in the form of an 
- evaluate function, 
- an initial implementation of the function to evolve, which can be trivial, and potentially a skeleton.

Islands:
- To encourage diversity, they adopt an islands model, also known as a multiple population and multiple-deme model.
- To sample from the program database, we first sample an island and then sample a program within that island, favouring higher-scoring and shorter programs
- Crucially, we let information flow between the islands by periodically discarding the programs in the worst half of the islands
- In practice, we set k = 2, as two functions lead to better results compared to just one, with diminishing returns beyond that.

---
### AlphaEvolve

In each round, a prompt sampler selects a parent program along with other useful prior programs or ideas. An LLM proposes a code diff. The system applies the diff, evaluates the candidate, and stores the program and its results for future sampling. 

The authors used Gemini 2.0 Flash and Pro as an ensemble. Flash handled high-throughput candidate generation, and Pro supplied occasional stronger suggestions.

FunSearch evolved a single Python function. AlphaEvolve instead evolves larger programs spanning multiple components. It evolves whole code files, uses frontier LLMs and richer context, and supports multiple evaluation metrics.

---
### GEPA: Prompt evolution
[Youtube video on GEPA](https://www.youtube.com/watch?v=4sX_He5c4sI)

Run -> Reflect -> Keep pareto pool

1. Run:
Run on few examples and collect feedback

2. Reflect:
An LLM reeads the feedback and generates a new prompt

3. Keep pareto pool:
keep prompts that even win on one example

Loop keeps only best, and gets stuck in local optima

GEPA can optimize anything that can be expressed as piece of text, and can be scored. Eg. Python

---
### ShinkaEvolve
[Blog post on ShinkaEvolve](https://sakana.ai/shinka-evolve/)
[Youtube](https://youtu.be/EInEmGaMRLc?si=zo4lwRg_nVPFVo8D)


## Constraints
Model:
- BF16
- temperature 0.99
- top-p 0.95
- max output tokens 8000

Program:
- initial program given
- Prompt must not include program code written outside the run, it can use programs written within the run
- Code and configuration must remain same across tasks, only prompt can change

Free to design prompt and context(prompt.system message)
Each task can have different prompt

Time:
- 5hr for prism, cloudcast, signal processing
- 10hr for triangle and circle
- 500 evaluation budget

Additional LLM calls for reflection, critique, multi-agent approaches, or other purposes are allowed and do not count toward the evaluation budget.

Setup:
- log the programs generated throughout each run, including their evaluation scores on train sets and relevant metadata
- Use this log to score the logged programs on the validation set and select the one you submit

Data:
- The training set must be used exclusively for heuristic discovery and fitness evaluation during search,
- while the validation set should be used to select the best heuristic for submission