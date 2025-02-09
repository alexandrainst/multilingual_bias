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

We could measure **stereotyping** by generating texts that are either direct stereotypes or
anti-stereotypes, but also texts that are consequences of either sterotyping or
anti-stereotyping, and measuring (some variant of) perplexity on these texts. This will
be possible for all three types of models.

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
