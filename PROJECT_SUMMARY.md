# Project Summary — in plain language

## The problem
We want to spot defects in factory images (scratches, dents, missing parts) when we
only have **1–2 "good" photos** of a product we've never seen before. No defect
examples, no retraining. This is called **few-shot anomaly detection**.

## The one idea behind everything
Take a photo, and a neural network turns each little patch of it into a list of numbers
(a point in space). It turns out the "normal" patches of a product all sit near a flat
**surface** in that space. A **defect is a patch that sticks out** of the surface.
So: *measure how far a patch sticks out → that's the anomaly score.* Simple.

## The three ways to do "Model 3" (this is the choice we're making)

| Option | What it does | Verdict |
|---|---|---|
| **FiLM** (old) | Lets the network reshape the *query* image's own features | ❌ **Broken** — a defect can reshape itself to look normal and hide. We measured it fail (0.78). |
| **Direct PCA** (SubspaceAD) | For each new product, compute the "normal surface" fresh from the few photos | ✅ Strong, but **wobbly with only 1–2 photos**. This is the competitor. |
| **Amortized subspace** (ours) | *Learn* how to draw a good surface from few photos, using experience from many products | ✅ **Best for us** — stable even with 1–2 photos; this is our new idea. |

**Why FiLM fails and ours doesn't:** FiLM lets the query change itself, so a defect can
cheat. Ours defines the surface **only from the good reference photos** and just measures
the query against it — the query can't cheat. Safe by design.

**Our idea in one line:** instead of re-computing the normal surface from scratch every
time (which is shaky with 1–2 photos), we *train a model that has seen many products* to
draw a good surface instantly. Like an experienced inspector who needs fewer samples.

## What we've shown so far (real numbers, on a controlled test)
With only **1 reference photo**, our method scores **0.90** vs **0.55** for plain PCA
(higher = better; the gap is statistically strong). The advantage is biggest with 1–2
photos and shrinks as you add more — which is exactly the point: **we win where data is
scarcest.**

Honesty check: when products share *no* common structure, our method gives no benefit
(as expected). So the gain is real, not a trick.

## The one honest catch
On a very strong backbone (DINOv2), plain PCA is already excellent (~98%), so our extra
benefit is small there. On weaker features it's large. So we test **both** — that
contrast is actually part of the story ("when does learning to draw the surface help?").

## Where things stand
- ✅ Method coded, tested, and working.
- ✅ Controlled results done (the numbers above).
- ⏳ Real factory-dataset (MVTec) numbers — need a GPU run (one command, ready to go).
- ⏳ Paper draft + slides done; the final results table fills in after the GPU run.
- ⏳ Two small approvals from the advisor (use DINOv2 features; switch Model 3 to this).

## Bottom line
**Model 3 = the amortized (meta-learned) subspace.** It's safe, it's our contribution,
and it wins exactly in the hard 1–2-shot setting we care about.
