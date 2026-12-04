"""Student-style versions of the 96 Step 5 questions (USER draft 2026-10-22; same meaning, gold pages and Bloom level).
Written the way a student types: informal, lowercase, sometimes vague, without the book's exact term when a student
would not know it, sometimes small typos."""
import csv
S = {
"Q001": "what do the letters in peas mean? we had it in the agents lecture",
"Q002": "what was that turing test thing again",
"Q003": "why is it ok for a rational agent to not know everything? isnt that a problem",
"Q004": "i dont really get what 'rational' means for an agent, can u explain",
"Q005": "for the crossword example how do i decide if the environment is observable, deterministic, static etc?",
"Q006": "we have to describe a self driving taxi with the performance/environment/actuators/sensors thing, how do i do that",
"Q007": "why does the book go for 'acting rationally' and not just making the AI act like a human?",
"Q008": "agent that has a goal vs agent that has a utility... whats the difference really",
"Q009": "is AI actually dangerous or is that overhyped? are the benefits worth it",
"Q010": "if we just tell an AI to maximise one objective what could go wrong with that",
"Q011": "how would i build an agent that can react fast but also plan ahead when it has time",
"Q012": "i want to make a chess agent that gets better by itself, what parts does it need",
"Q013": "my heuristic has to be admissible, what does that even mean",
"Q014": "what is a heuristic in search exactly",
"Q015": "how does the search that keeps increasing the depth limit work",
"Q016": "why does the search that always expands the cheapest path so far end up with the cheapest solution",
"Q017": "bfs with 10 children per node and the goal at depth 5, how many nodes is that roughly",
"Q018": "how do i calculate the sum of distances of the tiles for the 8 puzzle",
"Q019": "greedy search vs a star, whats the actual difference",
"Q020": "whats the actual difference between bfs and dfs, they both just visit nodes??",
"Q021": "my computer doesnt have much memory and i dont know how deep the solution is, which blind search should i use",
"Q022": "is a* always the best? are there cases where you shouldnt use it",
"Q023": "how do i turn finding a route in my city into a search problem? like what are the states and actions",
"Q024": "how do i come up with a heuristic for a new puzzle that never overestimates? someone said remove some rules",
"Q025": "what is the alpha beta thing in game trees",
"Q026": "what does zero sum mean for games",
"Q027": "why does it matter in which order the moves are checked when pruning",
"Q028": "how does minimax decide what move to play",
"Q029": "how do i handle dice in game search like in backgammon",
"Q030": "i have a small game tree with two levels, how do i get the value at the top",
"Q031": "why dont chess engines just search until the game ends? why the scoring function",
"Q032": "monte carlo tree search vs alpha beta, how are they different",
"Q033": "why do go programs use monte carlo instead of alpha beta, is it really better",
"Q034": "are game search algorithms actually that good? whats wrong with them",
"Q035": "how would game search even work for cards when you cant see what the other player has",
"Q036": "how do i make a function that scores a checkers position",
"Q037": "what is a KB in logic agents",
"Q038": "what is a horn clause",
"Q039": "what does it mean that one sentence 'follows' from another, the |= symbol",
"Q040": "how does resolution actually prove something",
"Q041": "in the wumpus game how does the agent know a square is safe from breeze and stench",
"Q042": "how do i get a sentence into cnf, the and of ors form",
"Q043": "checking all models vs proving with rules, whats the difference",
"Q044": "forward vs backward chaining?",
"Q045": "is propositional logic actually good enough for the wumpus agent or does it break down",
"Q046": "when should i use the random local search sat solver instead of the backtracking one",
"Q047": "how would i write rules in propositional logic for a simple house alarm",
"Q048": "can logic be used to make a plan for the agent? how",
"Q049": "what is a prior, like in probability",
"Q050": "what is bayes rule",
"Q051": "what does independent mean for two variables",
"Q052": "why cant we just use logic when things are uncertain, why probability",
"Q053": "the test is 99% accurate but the disease is rare, so what are my chances if i test positive? how do i calculate that",
"Q054": "how do i get P(a|b) from the big joint probability table",
"Q055": "conditional independence vs normal independence, i keep mixing them up",
"Q056": "why is naive bayes so much easier to compute, whats the trick",
"Q057": "why should anyone follow the probability axioms, are they even reasonable",
"Q058": "naive bayes assumes words are independent which is obviously wrong, so why does it still work for text",
"Q059": "how do i use probabilities in wumpus world to pick the least risky square",
"Q060": "how would i build a spam filter with naive bayes",
"Q061": "what is a bayes net",
"Q062": "what is a cpt in bayesian networks",
"Q063": "how does variable elimination make inference faster",
"Q064": "what does markov blanket mean",
"Q065": "how do i calculate P(burglary) when john and mary both call",
"Q066": "how does rejection sampling work in a bayes net",
"Q067": "exact vs approximate inference in bayes nets?",
"Q068": "likelihood weighting vs gibbs sampling, whats different",
"Q069": "can we always do exact inference in a bayes net or do we need sampling sometimes",
"Q070": "why do we need causal networks if we already have bayes nets",
"Q071": "how do i put continuous stuff like price into a bayes net together with discrete variables",
"Q072": "how would i build a bayes net for figuring out why my car wont start",
"Q073": "what is an mdp",
"Q074": "what is gamma in mdps",
"Q075": "what is the bellman equation saying in normal words",
"Q076": "what is a policy in an mdp",
"Q077": "how do i do one round of value iteration on a grid world",
"Q078": "how do i add up rewards over time when later ones count less",
"Q079": "whats a pomdp and how is it different from a normal mdp",
"Q080": "value iteration vs policy iteration?",
"Q081": "which one is faster, value iteration or policy iteration? when do i pick which",
"Q082": "is the gittins index thing actually a good way to solve bandits",
"Q083": "how do i model a robot on a slippery grid as an mdp",
"Q084": "if there are a few slot machines how do i decide which one to play to win the most",
"Q085": "what is q learning",
"Q086": "what is reinforcement learning",
"Q087": "how does td learning update the values",
"Q088": "explore vs exploit, whats the tradeoff",
"Q089": "how do i estimate the value of each state just by averaging over a few runs",
"Q090": "how do i update a q value after one step",
"Q091": "sarsa vs q learning, arent they the same update rule?",
"Q092": "passive vs active rl?",
"Q093": "should i learn a model of the environment or just do td learning? which is better",
"Q094": "can giving extra rewards to help the agent learn backfire",
"Q095": "can a robot learn a task by watching me do it instead of getting rewards",
"Q096": "how would i make an rl agent that learns to play a simple video game",
}
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, ".")
from backend.pedagogy.bert_bloom_classifier import BertBloomClassifier
path = "data/rag_eval/ai_course/step5_questions_DRAFT.csv"
rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
assert set(S) == {r["id"] for r in rows}
preds = BertBloomClassifier("models/bloom_bert_study2").predict_batch([S[r["id"]] for r in rows])
for r, p in zip(rows, preds):
    r["student_question"] = S[r["id"]]
    r["bert_bloom_student"] = p.level.value
    r["bert_conf_student"] = round(p.confidence, 3)
    r["bert_agrees_student"] = "yes" if p.level.value == r["bloom"].lower() else "NO - please decide"
    r["user_ok_student"] = ""
cols = list(rows[0].keys())
order = ["id", "lecture", "chapter", "bloom_level", "bloom", "question", "bert_bloom", "bert_confidence", "bert_agrees",
         "student_question", "bert_bloom_student", "bert_conf_student", "bert_agrees_student",
         "n_places", "gold_places", "gold_pages", "check_phrases", "split",
         "user_ok", "user_ok_student", "user_bloom", "user_gold_pages", "user_notes"]
assert set(order) == set(cols)
with open(path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=order); w.writeheader(); w.writerows(rows)
a = sum(r["bert_agrees_student"] == "yes" for r in rows); b = sum(r["bert_agrees"] == "yes" for r in rows)
same = sum(r["bert_bloom_student"] == r["bert_bloom"] for r in rows)
print(f"BERT agrees with drafted level: direct {b}/96, student-style {a}/96; BERT same level for both versions {same}/96")
