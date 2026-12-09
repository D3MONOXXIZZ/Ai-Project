# Movie Recommender

Domain vocabulary for the Hybrid Movie Recommendation System built on MovieLens 100K.

## Users

**Existing User**:
A MovieLens 100K user with historical rating records present in the training split.
_Avoid_: warm user, returning user, known account

**Cold-Start User**:
A new user with no historical ratings who onboards by selecting preferred genres and may optionally submit session ratings.
_Avoid_: guest, anonymous user, new account

## Recommendation & Evaluation

**Candidate Pool**:
The set of movies in the catalog that a user has not rated in their training history, eligible for scoring and ranking.
_Avoid_: unseen catalog, unrated list

**Relevant Item**:
A movie in a user's held-out evaluation set whose ground-truth rating is at least 4.0 out of 5.0.
_Avoid_: liked movie, positive item, hit

**Temporal Split**:
A per-user chronological 80/20 partition of ratings where each user's earliest 80% form training data and most recent 20% form the held-out test set.
_Avoid_: random split, global time split

## Scoring & Explanations

**Predicted Rating**:
A model's estimated preference score for a user–movie pair on the 1.0–5.0 MovieLens rating scale.
_Avoid_: raw score, similarity score

**Blend Weight (`α`)**:
The scalar weight in `[0, 1]` controlling the Item-Item Collaborative Filtering share versus the Content-Based share (`1 - α`) in a Weighted Hybrid prediction.
_Avoid_: ratio, mix factor

**Effective Blend Weight (`α_eff`)**:
The dynamically scaled blend weight for a Cold-Start User that ramps linearly from `0` to `α` over their first 5 session ratings.
_Avoid_: cold-start weight, ramp factor

**Genre Match Score**:
The cosine similarity between a movie's TF-IDF genre vector and a Cold-Start User's selected genre profile, tie-broken by Bayesian-smoothed community rating when the user has zero ratings.
_Avoid_: genre overlap, content score

**Recommendation Explanation**:
A deterministic, evidence-backed summary attached to each recommended movie citing the top contributing liked movies and/or matched genres.
_Avoid_: rationale, justification, LLM summary
