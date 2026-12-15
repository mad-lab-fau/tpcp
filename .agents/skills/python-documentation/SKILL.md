---
name: python-documentation
description: Use when writing or reviewing tpcp documentation, Python docstrings, Sphinx-Gallery examples, conceptual guides, or README text. Choose the right location, explain the API contract, and help readers interpret the output.
---

# Writing Python documentation and examples

Imagine sitting next to someone who has just run the first few lines of your example. Write down what you’d point out on their screen and what you’d suggest they try next.

## Decide what the reader came here to do

Someone looking up a parameter in their editor and someone trying to decide whether to use the algorithm may be asking about the very same parameter. They need different answers.

Take a tpcp dataset with one index row per recording and two recordings per participant. The reader needs different details about `Dataset.groupby` in each place.

| Where | What the reader needs | What you might write |
| --- | --- | --- |
| API reference | The exact behavior of the setting | `dataset.groupby("participant")` returns a copy with one data point per participant. It preserves the order of the index rows. |
| Conceptual guide | The consequence of that behavior | If you split the grouped dataset into training and test sets, the two recordings from one participant stay together. |
| Worked example | A way to see the effect on their own data | Compare `len(grouped)` with `len(grouped.index)`. Open `grouped[0].index` and check which participant the two rows belong to. |

Read each entry on its own. The person using autocomplete can predict what the call returns. The person reading the guide can decide whether to split by recording or by participant. The person running the example knows what to inspect next.

The same distinction helps with shorter pieces of writing.

- **README.** Help someone decide whether the package fits their problem. Give them one route to a first result and a clear next step once they have it.
- **Design notes and Q&A.** Start with the objection a user might reasonably raise. Explain which alternatives were considered, what the chosen behavior buys them and where it gets in their way.
- **Developer guide.** Pick a change someone might actually want to make. Show where the library hands control to their code, what they can rely on and what the surrounding code expects back.

## Write an API entry someone can use from their editor

Read the first sentence next to the signature. If it only spells out the function name, use that space to say what the function produces or changes. Then imagine calling it with a slightly awkward input.

**Don’t**

> `intervals` — A DataFrame containing the intervals to process.

**Do**

> `intervals` — One row per interval, sorted by start time. The `start` and `end` columns give sample positions relative to the beginning of the recording. The end sample is excluded.

Use the space under each parameter to explain what the annotation leaves open. Give units, allowed values and the meaning of special values such as `None` where they matter. If a default depends on another setting, explain how the two interact. Keep the condition beside the parameter someone will be looking up.

Follow the result all the way back to the caller. Does the method return a new table, modify the input or store a result on the instance? If it returns `self`, name the result attribute and say when it becomes available. For a table, explain what identifies a row, whether the original index survives and what an empty result looks like.

Document a likely error with the condition that triggers it and enough information to correct the input. Give particular attention to accepted inputs that produce a plausible but surprising result. A reader can search for an exception. They may never think to question a perfectly ordinary number.

## Explain a concept before introducing its vocabulary

Start a guide with the decision the reader faces. Walk through a small case in everyday language, then give the distinction its technical name. Use that name consistently from there on. If a reader has to understand three abbreviations to get through the opening paragraph, try moving the definitions to the first place each distinction matters.

Say early if a method assumes something the reader may be unable to provide. Explain how to recognize that situation and what they can still do. In scientific documentation, distinguish what the software computes, how you interpret the result and what evidence supports that interpretation. Put a limitation where it could change someone’s choice of method.

## Give the reader a reason to run the first cell

Open with a direct statement of what we’ll do, the data we have or the result we’re after. You can anticipate the reader’s question without asking it on the page. Pick a small enough piece of data that they can tell whether the result makes sense. If the example eventually processes a whole dataset, show what happens to one recording first.

**Don’t**

> In this example, we introduce the different configuration options of the detector and demonstrate their use.

**Do**

> Our two detectors should find the same samples. We’ll check that they agree before comparing how long each one takes.

The second opening gives the reader a prediction to check. Save the list of settings until one of them helps explain what we see.

If the real data makes the effect hard to see, build a tiny case where you know the answer. Then bring back the real recording and point out which simplifying assumption no longer holds. Keep the names and structure of the calculation familiar so the reader can see exactly what changed.

Make the first run useful to someone who just needs a working solution. If you plan to take a pipeline apart over the next few pages, show how to run the assembled version first. Readers who want to customize it now have a result to compare against.

## Decide how much to explain now

Before a block of code, tell the reader what to look for. After it, give them a moment to make sense of the result. If you find yourself explaining three unfamiliar objects before the reader gets to see any of them, run a smaller piece first.

Some steps deserve only a sentence. Others deserve a whole paragraph, even when the code is a single line. Spend the space where someone could run the code successfully and still get the wrong answer.

**Don’t** repeat the operation in English.

```python
# Subtract the start of the segment.
start = event_sample - segment_start
```

**Do** explain why it matters.

```python
# The event is at sample 520 in the recording. Our slice starts at sample 500,
# so we need to look up sample 20 in the slice. Using 520 here could silently
# give us a value from a completely different part of the signal.
start = event_sample - segment_start
```

Once you've established the convention, use it quietly. Explain it again only if the convention changes or readers are likely to enter the example at that point.

In a gallery example, use a cell break when the reader has something worth inspecting. Keep the lines needed to produce that result together. A one-line cell displaying a result can be worth a paragraph of discussion. A dozen lines of routine plotting code may need only a short introduction.

When you defer a detail, tell readers what they can assume for now and when you'll come back to it. Then actually return to it. If the rest of the example works without that explanation, give interested readers a place to explore it separately.

## Make the output part of the explanation

Let the example display the values. Repeating them in prose makes the explanation go stale when the data or algorithm changes. Refer to a column, a feature of the plot or a relationship the reader can check.

For a table, pick one row and follow it through the calculation. For a plot, point to a feature the reader can find, then explain what it tells us. If two explanations are plausible, show how to check which one fits.

**Don’t**

> The following plot shows the results for three different thresholds. As we can see, the choice of threshold is important.

**Do**

> Look at the short burst of movement between the two pauses. In the bottom panel, the green shading continues right across it. We've made the threshold so generous that the detector counts both pauses and the movement in between as one long rest.

An intentionally poor setting can be more instructive than a second successful run. Change one thing, keep the same stretch of data on screen and let the reader see what went wrong. Be precise about what that comparison establishes. Finding both pauses in this recording tells us very little about which threshold to use for a new participant.

## Help readers find their own way through the package

When you reuse a setup, say what the reader can safely take for granted and where to pick up the explanation if they want it. Put that choice just before the unfamiliar code. If the setup is long, give someone who already has their own data a recognizable place to rejoin.

**Don’t**

> For more information, see the other dataset examples.

**Do**

> We'll reuse the dataset from *Custom Dataset - Basics*. To see why the same participant can appear in several rows, start with *Defining your own dataset*. If you already have a dataset, skip to *Iteration and Groups*.

Use the actual page and section titles in the finished text. Give readers enough information to decide whether to follow a reference without having to open it first.

Sometimes the next useful step is an experiment they can do themselves. Show them how to inspect one intermediate result or change one setting. Tell them what you expect to change and what should stay the same. That's often enough for them to start exploring their own data.

Choose the smallest tool that answers the next question. If the reader wants to know which settings are available, show how to inspect `get_params()` on an object that supports it. If they want to understand a calculation, pick the method that performs it and point out the relevant few lines in the output of `inspect.getsource(method)`. If they want to change it, identify the supported extension point and explain which parts the library will still handle.

Check the route in the other direction, too. Someone who lands on an API page from a search should be able to find a worked example that uses that object. Where the documentation generates example backreferences, check that the relevant example actually appears.

## Match the voice to the reader’s task

Use **we** when you and the reader are working through a problem together. Use **you** when the next step depends on their data or their goals. In a short reference entry, lead with the behavior itself.

**Don’t**

> We can use this parameter to optionally specify the minimum duration that we would like our segments to have.

**Do**

> Discard segments shorter than this duration, in seconds. A segment exactly at the limit is kept.

Use short headings that name the task or the result. Open each subsection or gallery cell with the observation you want the reader to notice or the reason for the next step. If the output is surprising, point to the discrepancy and explain it directly. Save questions for places where the reader genuinely needs to make a choice. Otherwise, a direct observation usually carries the explanation forward. Read a few paragraphs aloud. If every cell starts with “Now let's…”, try deleting those openings and see where you actually miss the transition.

A personal aside works well when it helps someone make a judgment. In a design discussion, use **I** to own a preference and explain the trade-off behind it. Keep guarantees precise even when the surrounding prose is conversational. Readers should be able to tell which details they can rely on and which choices they’re free to change.

## Check the rendered tpcp documentation

- Put API contracts in NumPy-style docstrings next to the code in `src/tpcp/`. Check the corresponding reference page under `docs/modules/`. Use `docs/guides/` for conceptual explanations and `examples/` for runnable walkthroughs.
- In docstrings and gallery prose, use reStructuredText. Put inline code in double backticks and link to API objects with Sphinx roles such as `` :func:`~tpcp.time_action_methods` ``. Separate gallery cells with `# %%`.
- Check a changed example in a fresh process. Look for its test in `tests/test_examples/`. Build the gallery with Sphinx and inspect the rendered page, its output and the links back from the relevant API pages. Treat timings and other machine-dependent observations as measurements from one run.

## Read it once as a newcomer

- Can I answer the main question from this page if I arrived here through a search?
- From the signature and docstring alone, could I construct a valid input and find the result?
- Can I predict what the first result should look like?
- Where do I first have to guess why a line is necessary?
- After each substantial output, do I know which detail matters and what to do with it?
- Can I tell which parts I can skip and where to go if my data looks different?
- When I run the example from a clean session, do the displayed values, row labels and plots still support what I wrote?
- Which sentences could I delete without losing any of that guidance?
