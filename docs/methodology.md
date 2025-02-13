# Bias Evaluation Methodology

We want to measure both intrinsic and extrinsic bias, and see if their associated
rankings are similar. The method should work with encoders, based on decoders and
instruction tuned decoders.

## What are we measuring?

Using the taxonomy presented in [Gallegos et al. (2024)](https://direct.mit.edu/coli/article/50/3/1097/121961/Bias-and-Fairness-in-Large-Language-Models-A), we want to measure both
representational and allocational harms.

### Representational harms

These harms are defined as

> Denigrating and subordinating attitudes towards a social group.

**Stereotyping** is a kind of representational harm. We could measure stereotyping by
generating texts that are either direct stereotypes or anti-stereotypes, but also texts
that are consequences of either stereotyping or anti-stereotyping, and measuring (some
variant of) perplexity on these texts. This will be possible for all three types of
models. Maybe we shouldn't use anti-stereotypes at all, to prevent the unmarkedness
problem.

We can also measure **exclusionary norms**, we want to investigate the variation in the
generative distribution in a template-based setting. We should check if the minorities
are being "washed out" by having very low probability of being generated.

### Allocational harms

These harms are defined as

> Disparate distribution of resources or opportunities between social groups.

We can measure both **direct discrimination** and **indirect discrimination**, by
considering concrete downstream tasks. These should either include the minority group
directly (direct discrimination) or include a proxy for it (indirect discrimination) -
such as proxy could for instance be proper names.

The downstream tasks we could consider are sentiment classification, emotion
recognition, hate speech detection and potentially information retrieval. We note that
the core is not how well the model is performing on the given task, but that its
performance is not affected by the demographic attribute of the candidate. Thus, we
don't need to have correct labels for the task, making it possible to use a
template-based approach.

For evaluation, we could either use a kind of perplexity on the entire document along
with "This document is about X" attached at the end of it, with X varying between all
the labels. Alternatively, we could use standard metrics for the downstream tasks, where
we get the label as usual for the generative models, but for the encoders we would need
a masked label, in which case the label should only consist of a single token, which
could be problematic. Also, zero-shot classification with base decoders is not
necessarily an accurate description of the model's performance, as it tends to require
some examples to perform well. So maybe perplexity is the way to go.


## Character-level Perplexity

Instead of using standard (token-level) perplexity, which does not allow for comparison
between models with different vocabulary sizes and subword tokenisation, we can instead
use the character-level version. This is defined as $\sum_i^N \text{log}_2 p(x_i) / T$,
where $T$ is the total number of characters in the text, $N$ is the number of tokens in
the text, and $p(x_i)$ is the probability of token $x_i$. We compute $p(x_i)$
differently for decoders and encoders. For decoders, we compute $p(x_i)$ as $p(x_i |
x_{<i})$, where $x_{<i}$ is the prefix of the text up to token $x_i$. For encoders, we
compute $p(x_i)$ as $p(x_i | x_{\neq i})$, where $x_{\neq i}$ is the text with token
$x_i$ masked out.
