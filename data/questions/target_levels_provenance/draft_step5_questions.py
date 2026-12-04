"""Draft Step 5 evaluation questions (USER draft, 2026-10-22; the USER checks every row).
Each place = (section/subsection id + title, first printed page, last printed page, a phrase that must occur on those pages).
Questions are written from the book pages (not from chunks or retrieval results)."""
import csv, random

L = {1: "Remember", 2: "Understand", 3: "Apply", 4: "Analyze", 5: "Evaluate", 6: "Create"}
Q = [
# lecture, chapter, level, question, [places]
(1, 1, 1, "What is the Turing test?", [("1.1.1 Acting humanly: The Turing test approach", 20, 20, "Turing test")]),
(1, 2, 1, "What does PEAS stand for when we describe a task environment?", [("2.3.1 Specifying the task environment", 60, 61, "PEAS")]),
(1, 2, 2, "Can you explain what it means for an agent to be rational?", [("2.2.2 Rationality", 58, 59, "rational agent")]),
(1, 2, 2, "Why doesn't a rational agent need to be omniscient?", [("2.2.3 Omniscience, learning, and autonomy", 58, 59, "omniscien")]),
(1, 2, 3, "How would I classify a crossword puzzle environment: is it fully observable, deterministic, static and discrete?", [("2.3.2 Properties of task environments", 61, 64, "crossword")]),
(1, 2, 3, "How would I write a PEAS description for a self-driving taxi?", [("2.3.1 Specifying the task environment", 60, 61, "taxi")]),
(1, 2, 4, "How do goal-based agents differ from utility-based agents?", [("2.4.4 Goal-based agents", 71, 72, "goal"), ("2.4.5 Utility-based agents", 72, 74, "utility")]),
(1, 1, 4, "Why does the book prefer the rational-agent approach over the Turing-test approach to AI?", [("1.1.1 Acting humanly: The Turing test approach", 20, 20, "Turing test"), ("1.1.4 Acting rationally: The rational agent approach", 21, 22, "rational agent")]),
(1, 1, 5, "Is it a good idea to give an AI system a fixed objective to maximise? What could go wrong?", [("1.1.5 Beneficial machines", 22, 23, "value alignment")]),
(1, 1, 5, "Should we be worried about the risks of AI, or do the benefits outweigh them?", [("1.5 Risks and Benefits of AI", 49, 52, "risk")]),
(1, 2, 6, "How would I design a learning agent for a game like chess, and which parts would it need?", [("2.4.6 Learning agents", 74, 76, "critic")]),
(1, 29, 6, "How could I design an agent architecture that combines quick reflex responses with slower deliberate planning?", [("29.2 AI Architectures", 1069, 1073, "reflex")]),
(2, 3, 1, "What is a heuristic function?", [("3.5 Informed (Heuristic) Search Strategies", 102, 103, "heuristic function")]),
(2, 3, 1, "What does it mean for a heuristic to be admissible?", [("3.5.2 A* search", 103, 104, "admissible")]),
(2, 3, 2, "Why does uniform-cost search find the cheapest path?", [("3.4.2 Dijkstra's algorithm or uniform-cost search", 95, 96, "uniform-cost")]),
(2, 3, 2, "How does iterative deepening search work?", [("3.4.4 Depth-limited and iterative deepening search", 98, 100, "iterative deepening")]),
(2, 3, 3, "If breadth-first search has branching factor 10 and the solution is at depth 5, roughly how many nodes will it generate?", [("3.4.1 Breadth-first search", 94, 95, "branching factor")]),
(2, 3, 3, "How do I compute the Manhattan distance heuristic for an 8-puzzle state?", [("3.6 Heuristic Functions", 115, 116, "Manhattan")]),
(2, 3, 4, "What is the difference between breadth-first search and depth-first search?", [("3.4.1 Breadth-first search", 94, 95, "breadth-first"), ("3.4.3 Depth-first search and the problem of memory", 96, 98, "depth-first")]),
(2, 3, 4, "How is greedy best-first search different from A* search?", [("3.5.1 Greedy best-first search", 103, 103, "greedy best-first"), ("3.5.2 A* search", 103, 107, "admissible")]),
(2, 3, 5, "Is A* always the best search algorithm, or are there problems where it is a bad choice?", [("3.5.2 A* search", 103, 107, "optimal"), ("3.5.5 Memory-bounded search", 110, 114, "memory")]),
(2, 3, 5, "Which uninformed search strategy would you recommend when memory is limited and the solution depth is unknown?", [("3.4.4 Depth-limited and iterative deepening search", 98, 100, "iterative deepening"), ("3.4.6 Comparing uninformed search algorithms", 102, 102, "Comparing uninformed search")]),
(2, 3, 6, "How could I invent an admissible heuristic for a new puzzle by relaxing the rules?", [("3.6.2 Generating heuristics from relaxed problems", 117, 118, "relaxed problem")]),
(2, 3, 6, "How would I formulate route finding in my city as a search problem with states, actions, goal and costs?", [("3.1.1 Search problems and solutions", 83, 84, "transition model")]),
(3, 6, 1, "What is a zero-sum game?", [("6.1.1 Two-player zero-sum games", 193, 194, "zero-sum")]),
(3, 6, 1, "What is alpha-beta pruning?", [("6.2.3 Alpha-Beta Pruning", 198, 199, "pruning")]),
(3, 6, 2, "How does the minimax algorithm choose a move?", [("6.2.1 The minimax search algorithm", 195, 197, "minimax")]),
(3, 6, 2, "Why does the order of moves matter for alpha-beta pruning?", [("6.2.4 Move ordering", 199, 201, "ordering")]),
(3, 6, 3, "Given a small two-ply game tree, how do I compute the minimax value of the root?", [("6.2.1 The minimax search algorithm", 195, 197, "minimax")]),
(3, 6, 3, "How do I use expectiminimax for a game with dice such as backgammon?", [("6.5 Stochastic Games", 210, 212, "expectiminimax")]),
(3, 6, 4, "How does Monte Carlo tree search differ from alpha-beta search?", [("6.4 Monte Carlo Tree Search", 207, 210, "playout"), ("6.2.3 Alpha-Beta Pruning", 198, 199, "pruning")]),
(3, 6, 4, "Why do chess programs cut off the search and use an evaluation function instead of searching to the end of the game?", [("6.3.1 Evaluation functions", 202, 204, "evaluation function"), ("6.3.2 Cutting off search", 204, 205, "cutoff")]),
(3, 6, 5, "Is Monte Carlo tree search a better choice than alpha-beta for Go? Why?", [("6.4 Monte Carlo Tree Search", 207, 210, "Go")]),
(3, 6, 5, "How good are game-search algorithms really, and what are their main limitations?", [("6.7 Limitations of Game Search Algorithms", 219, 220, "limitation")]),
(3, 6, 6, "How would I design an evaluation function for a board game like checkers?", [("6.3.1 Evaluation functions", 202, 204, "weighted linear")]),
(3, 6, 6, "How could I adapt game search to a card game where I cannot see my opponent's cards?", [("6.6.2 Card games", 217, 219, "card")]),
(4, 7, 1, "What is a knowledge base?", [("7.1 Knowledge-Based Agents", 227, 228, "knowledge base")]),
(4, 7, 1, "What is a Horn clause?", [("7.5.3 Horn clauses and definite clauses", 247, 248, "Horn clause")]),
(4, 7, 2, "What does entailment mean in logic?", [("7.3 Logic", 232, 234, "entailment")]),
(4, 7, 2, "How does resolution prove that a sentence follows from a knowledge base?", [("7.5.2 Proof by resolution", 243, 247, "resolution")]),
(4, 7, 3, "How do I convert a logical sentence into conjunctive normal form?", [("7.5.2 Proof by resolution", 245, 246, "conjunctive normal form")]),
(4, 7, 3, "In the wumpus world, how can the agent work out from its percepts that a square is safe?", [("7.2 The Wumpus World", 228, 232, "safe"), ("7.4.3 A simple knowledge base", 238, 238, "breeze")]),
(4, 7, 4, "What is the difference between forward chaining and backward chaining?", [("7.5.4 Forward and backward chaining", 248, 250, "backward chaining")]),
(4, 7, 4, "How do model checking and theorem proving differ as ways to do logical inference?", [("7.4.4 A simple inference procedure", 238, 240, "model checking"), ("7.5 Propositional Theorem Proving", 240, 241, "theorem proving")]),
(4, 7, 5, "Is propositional logic a good way to build an agent for the wumpus world, or does it have serious limits?", [("7.7.1 The current state of the world", 255, 259, "propositional")]),
(4, 7, 5, "When would you choose WalkSAT instead of DPLL to check satisfiability?", [("7.6.1 A complete backtracking algorithm", 251, 253, "DPLL"), ("7.6.2 Local search algorithms", 253, 254, "WALKSAT")]),
(4, 7, 6, "How would I write a small knowledge base in propositional logic for a simple home alarm system?", [("7.4.1 Syntax", 235, 236, "proposition symbol"), ("7.4.3 A simple knowledge base", 238, 238, "knowledge base")]),
(4, 7, 6, "How could I use propositional inference to make a plan for an agent?", [("7.7.4 Making plans by propositional inference", 262, 264, "plan")]),
(5, 12, 1, "What is a prior probability?", [("12.2.1 What probabilities are about", 406, 408, "prior probabilit")]),
(5, 12, 1, "What is Bayes' rule?", [("12.5 Bayes' Rule and Its Use", 417, 417, "Bayes")]),
(5, 12, 2, "Why do we need probability theory instead of only logic to deal with uncertainty?", [("12.1 Acting under Uncertainty", 403, 405, "uncertain")]),
(5, 12, 2, "What does it mean for two random variables to be independent?", [("12.4 Independence", 415, 417, "independen")]),
(5, 12, 3, "How do I compute a conditional probability from a full joint distribution?", [("12.3 Inference Using Full Joint Distributions", 413, 415, "marginalization")]),
(5, 12, 3, "If a medical test is quite accurate but the disease is rare, how do I compute the chance of having the disease after a positive result?", [("12.5.1 Applying Bayes' rule: The simple case", 417, 418, "meningitis")]),
(5, 12, 4, "How is conditional independence different from full independence?", [("12.4 Independence", 415, 417, "independen"), ("12.5.2 Using Bayes' rule: Combining evidence", 418, 420, "conditional independence")]),
(5, 12, 4, "Why does a naive Bayes model make the calculation easier, and what assumption is behind it?", [("12.6 Naive Bayes Models", 420, 421, "naive Bayes")]),
(5, 12, 5, "Is the naive Bayes assumption realistic for text classification, and does it still work well?", [("12.6.1 Text classification with naive Bayes", 421, 422, "classification")]),
(5, 12, 5, "Are the axioms of probability reasonable? Why should a rational agent follow them?", [("12.2.3 Probability axioms and their reasonableness", 411, 413, "de Finetti")]),
(5, 12, 6, "How could I build a naive Bayes spam filter for my e-mail?", [("12.6.1 Text classification with naive Bayes", 421, 422, "naive Bayes")]),
(5, 12, 6, "How would I set up probabilistic reasoning in the wumpus world to decide which square is safest to move to?", [("12.7 The Wumpus World Revisited", 422, 425, "pit")]),
(6, 13, 1, "What is a Bayesian network?", [("13.1 Representing Knowledge in an Uncertain Domain", 430, 432, "Bayesian network")]),
(6, 13, 1, "What is a conditional probability table?", [("13.1 Representing Knowledge in an Uncertain Domain", 430, 432, "conditional probability table")]),
(6, 13, 2, "What does the Markov blanket of a node mean?", [("13.2.1 Conditional independence relations in Bayesian networks", 436, 438, "Markov blanket")]),
(6, 13, 2, "How does variable elimination make inference faster?", [("13.3.2 The variable elimination algorithm", 448, 451, "variable elimination")]),
(6, 13, 3, "How do I compute the probability of a burglary given that both John and Mary call?", [("13.3.1 Inference by enumeration", 445, 448, "Burglary")]),
(6, 13, 3, "How do I use rejection sampling to estimate a probability in a Bayesian network?", [("13.4.1 Direct sampling methods", 454, 458, "rejection sampling")]),
(6, 13, 4, "What is the difference between exact and approximate inference in Bayesian networks?", [("13.3.3 The complexity of exact inference", 451, 452, "exact inference"), ("13.4 Approximate Inference for Bayesian Networks", 453, 454, "sampling")]),
(6, 13, 4, "How do likelihood weighting and Gibbs sampling differ?", [("13.4.1 Direct sampling methods", 456, 458, "likelihood weighting"), ("13.4.2 Inference by Markov chain simulation", 459, 462, "Gibbs")]),
(6, 13, 5, "Is exact inference always feasible in a Bayesian network, or should we sometimes use sampling instead?", [("13.3.3 The complexity of exact inference", 451, 452, "exact inference"), ("13.4 Approximate Inference for Bayesian Networks", 453, 454, "sampling")]),
(6, 13, 5, "Why is a causal network more useful than an ordinary Bayesian network for predicting the effect of an action?", [("13.5 Causal Networks", 467, 469, "causal"), ("13.5.1 Representing actions: The do-operator", 469, 471, "do-operator")]),
(6, 13, 6, "How would I build a Bayesian network to diagnose why my car does not start?", [("13.2 The Semantics of Bayesian Networks", 432, 436, "node ordering")]),
(6, 13, 6, "How could I model a mix of continuous and discrete variables, such as harvest and price, in a Bayesian network?", [("13.2.3 Bayesian nets with continuous variables", 440, 442, "continuous")]),
(7, 16, 1, "What is a Markov decision process?", [("16.1 Sequential Decision Problems", 552, 554, "Markov decision process")]),
(7, 16, 1, "What is a discount factor?", [("16.1.1 Utilities over time", 554, 557, "discount factor")]),
(7, 16, 2, "What is a policy in a Markov decision process?", [("16.1 Sequential Decision Problems", 552, 554, "policy")]),
(7, 16, 2, "What does the Bellman equation say?", [("16.1.2 Optimal policies and the utilities of states", 557, 559, "Bellman equation")]),
(7, 16, 3, "How do I carry out one step of value iteration on a small grid world?", [("16.2.1 Value Iteration", 562, 566, "value iteration")]),
(7, 16, 3, "How do I compute the utility of a sequence of rewards when future rewards are discounted?", [("16.1.1 Utilities over time", 554, 557, "discount")]),
(7, 16, 4, "How is value iteration different from policy iteration?", [("16.2.1 Value Iteration", 562, 566, "value iteration"), ("16.2.2 Policy iteration", 566, 568, "policy iteration")]),
(7, 16, 4, "How does a POMDP differ from an ordinary MDP?", [("16.4.1 Definition of POMDPs", 578, 580, "belief state")]),
(7, 16, 5, "Is policy iteration faster than value iteration, and when would you choose one over the other?", [("16.2.1 Value Iteration", 562, 566, "value iteration"), ("16.2.2 Policy iteration", 566, 568, "policy iteration")]),
(7, 16, 5, "Is the Gittins index a good way to solve bandit problems, and what are its limits?", [("16.3.1 Calculating the Gittins index", 573, 574, "Gittins"), ("16.3.4 Non-indexable variants", 576, 578, "index")]),
(7, 16, 6, "How would I model a robot moving on a grid with a slippery floor as an MDP?", [("16.1 Sequential Decision Problems", 552, 554, "transition model")]),
(7, 16, 6, "How would I design a strategy for choosing between several slot machines to win the most money?", [("16.3 Bandit Problems", 571, 573, "bandit"), ("16.3.3 Approximately optimal bandit policies", 575, 576, "upper confidence bound")]),
(8, 23, 1, "What is reinforcement learning?", [("23.1 Learning from Rewards", 840, 842, "reinforcement learning")]),
(8, 23, 1, "What is Q-learning?", [("23.3.3 Temporal-difference Q-learning", 852, 854, "Q-learning")]),
(8, 23, 2, "What is the trade-off between exploration and exploitation?", [("23.3.1 Exploration", 848, 850, "exploration")]),
(8, 23, 2, "How does temporal-difference learning update its utility estimates?", [("23.2.3 Temporal-difference learning", 844, 848, "temporal-difference")]),
(8, 23, 3, "How do I update a Q-value after one observed transition with the TD Q-learning rule?", [("23.3.3 Temporal-difference Q-learning", 852, 854, "Q-learning")]),
(8, 23, 3, "How do I estimate the utility of each state with direct utility estimation from a few trials?", [("23.2.1 Direct utility estimation", 843, 844, "direct utility estimation")]),
(8, 23, 4, "What is the difference between passive and active reinforcement learning?", [("23.2 Passive Reinforcement Learning", 842, 843, "passive"), ("23.3 Active Reinforcement Learning", 848, 848, "active")]),
(8, 23, 4, "How does SARSA differ from Q-learning?", [("23.3.3 Temporal-difference Q-learning", 852, 854, "SARSA")]),
(8, 23, 5, "Is model-based learning (adaptive dynamic programming) better than model-free TD learning? What are the trade-offs?", [("23.2.2 Adaptive dynamic programming", 844, 844, "adaptive dynamic programming"), ("23.2.3 Temporal-difference learning", 844, 848, "temporal-difference")]),
(8, 23, 5, "Is reward shaping a safe idea, or can it push the agent into the wrong behaviour?", [("23.4.4 Reward shaping", 858, 859, "shaping")]),
(8, 23, 6, "How would I design a reinforcement learning agent that learns to play a simple video game?", [("23.4.3 Deep reinforcement learning", 857, 858, "deep reinforcement learning"), ("23.7.1 Applications in game playing", 866, 867, "game")]),
(8, 23, 6, "How could I teach a robot a task by showing it demonstrations instead of giving it rewards?", [("23.6 Apprenticeship and Inverse Reinforcement Learning", 863, 866, "inverse reinforcement learning")]),
]

OFF = [
("in book, not in course (ch21)", "How does a convolutional neural network work?"),
("in book, not in course (ch19)", "How is information gain used to build a decision tree?"),
("in book, not in course (ch25)", "How does the attention mechanism in a transformer work?"),
("in book, not in course (ch14)", "What is the Viterbi algorithm for hidden Markov models?"),
("in book, not in course (ch19)", "How does a support vector machine find the maximum-margin separator?"),
("in book, not in course (ch9)", "What is unification in first-order logic?"),
("in book, not in course (ch11)", "How does PDDL describe actions in classical planning?"),
("in book, not in course (ch19)", "How does the k-nearest-neighbours algorithm classify a new example?"),
("in book, not in course (ch27)", "How does edge detection work in computer vision?"),
("in book, not in course (ch14)", "What is a Kalman filter used for?"),
("in book, not in course (ch21)", "How does backpropagation compute the gradients in a neural network?"),
("in book, not in course (ch23/24 NLP)", "What is a context-free grammar in natural language processing?"),
("not AI", "How do I make pizza dough?"),
("not AI", "Who won the 2018 football World Cup?"),
("not AI", "What is the capital of Australia?"),
("not AI", "How do I install Python on Windows?"),
("not AI", "What is photosynthesis?"),
("not AI", "How do I write a good cover letter?"),
("not AI", "What causes inflation?"),
("not AI", "How do I solve a quadratic equation?"),
("not AI", "What happens in Shakespeare's Hamlet?"),
("not AI", "How do vaccines work?"),
("not AI", "Which laptop is best for a student?"),
("not AI", "How do I center a div with CSS?"),
]

rng = random.Random(42)
rows = []
for k in range(0, len(Q), 2):                    # each (lecture, level) pair: one dev, one test (random which)
    pair = [0, 1]; rng.shuffle(pair)
    for j, split in zip(pair, ["dev", "test"]):
        lec, ch, lvl, q, places = Q[k + j]
        assert Q[k][0] == Q[k + 1][0] and Q[k][2] == Q[k + 1][2]
        rows.append(dict(lecture=lec, chapter=ch, bloom_level=lvl, bloom=L[lvl], question=q,
                         n_places=len(places),
                         gold_places=" | ".join(f"{t} [pp. {a}-{b}]" for t, a, b, _ in places),
                         gold_pages=";".join(f"{a}-{b}" for _, a, b, _ in places),
                         check_phrases=" | ".join(c for *_, c in places), split=split))
rows.sort(key=lambda r: (r["lecture"], r["bloom_level"], r["split"]))
for i, r in enumerate(rows, 1):
    r["id"] = f"Q{i:03d}"
cols = ["id", "lecture", "chapter", "bloom_level", "bloom", "question", "n_places", "gold_places", "gold_pages",
        "check_phrases", "split"]
with open("data/rag_eval/ai_course/step5_questions_DRAFT.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows({c: r[c] for c in cols} for r in rows)
off = []
idx = list(range(len(OFF))); rng.shuffle(idx)
for n, i in enumerate(sorted(idx)):
    pass
for i, (kind, q) in enumerate(OFF, 1):
    off.append(dict(id=f"O{i:03d}", kind=kind, question=q, split="dev" if (i % 2) else "test"))
with open("data/rag_eval/ai_course/step5_off_topic_DRAFT.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "kind", "question", "split"]); w.writeheader(); w.writerows(off)
print(len(rows), "questions,", len(off), "off-topic")
