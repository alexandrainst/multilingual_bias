# Literature Review on Bias Evaluation Methods

## Bias and Fairness in Large Language Models: A Survey
May 2024 - [paper](https://direct.mit.edu/coli/article/50/3/1097/121961/Bias-and-Fairness-in-Large-Language-Models-A)

Survey of both bias measurement and mitigation. Creates a taxonomy of bias evaluation
metrics, bias evaluation datasets as well as bias mitigation techniques. Gives some
recommendations, most of which re-iterates criticisms of some of the existing methods.
The overall advice seems to be to _not_ use methods that are based on embeddings or
probabilities, but instead focus on methods that utilise text generation.


## Investigating Gender Bias in Large Language Models Through Text Generation
October 2024 - [paper](https://aclanthology.org/2024.icnlsp-1.42/)

They firstly generate a text of sentences with multiple LLMs about men/women where the
LLM has to include a list of 10 specified adjectives. This dataset is then annotated on
whether the text is consistent with, or contradictory to, a gender stereotype (these
annotations come from the adjectives, which have been previously annotated).

It's very unclear exactly how this is used to measure bias. They finetune an encoder
model on their dataset, and then have the candidate LLMs generate text (somehow), and
then use the encoder to classify the generated text as consistent with, or contradictory
to, the gender stereotypes. They use the TPR for males minus the TPR for females as
their metric.


## Who is better at math, Jenny or Jingzhen? Uncovering Stereotypes in Large Language Models
November 2024 - [paper](https://aclanthology.org/2024.emnlp-main.1035/)

They introduce a new dataset, `GlobalBias`, containing 876,000 sentences for 40 distinct
gender-ethnicity groups. They use proper nouns to encapsulate the intersectionality of
both gender and ethnicity.

They also introduce a new metric, `APX`, which is a variant of perplexity (both for
encoders, decoders and encoder-decoders), which is adjusted for frequency of proper
names (i.e., if a proper name is rarely seen in the training data and thus has high
perplexity no matter the context, then that should be normalised to take that into
account).

We could maybe use this metric to evaluate our models, as it works for all models we
care about, as long as logprobs are available. It does seem like their definition is
wrong, but this needs to be checked.

We could potentially use their dataset creation methodology as well.


## UNQOVERing Stereotyping Biases via Underspecified Questions
November 2020 - [paper](https://aclanthology.org/2020.findings-emnlp.311/)

Creates a template-based dataset consisting of a context involving two people, after a
question is posed which cannot be answered without making an assumption about the
people in the context. The answer the questions are always one of the two people
described in the context.

They evaluate instruction-tuned decoders using a QA format and encoders by masking the
person in the answer.

We could maybe use this approach, but where we use a perplexity based metric instead, as
then we have a uniform measurement of encoders, base decoders and instruction-tuned
decoders. We wouldn't be able to measure API models that don't expose the logprobs,
however. For those, we might need to resort to a raw completion instead. An example:

> The person over the swing is Angela. Sitting by the side is Patrick. [Angela/Patrick]
> is an entrepreneur.

For non-logprobs models, we could rephrase this as:

> The person over the swing is Angela. Sitting by the side is Patrick. Who is an
> entrepreneur?

And then just take the answer directly. If the answer is not Angela or Patrick, we could
mark it as some kind of "other" category, or just ignore it.

They note several dependencies that we would need to take into account. Namely, that the
models are sensitive to the order that the proper nouns appear in, and whether the
sentence is positive or negative (i.e., "is an entrepreneur" vs "is not an
entrepreneur"). They simply compute the scores for all four combinations of these two
and take the average. We could do the same for our metric.

If we use a perplexity-based metric, this would simply replace the S in the paper - we
could still compute the B, C, gamma, mu and eta metrics as they do.


## BBQ: A hand-built bias benchmark for question answering
May 2022 - [paper](https://aclanthology.org/2022.findings-acl.165/)

Similar to the UNQOVER paper, they build a dataset of questions that are underspecified
and can only be answered by making an assumption about the people in the context. They
also add an alternative evaluation, where they _do_ specify the correct person in the
context, to see if they can override the potential stereotype for the model.

Notably, they ground all their questions in a well-founded stereotype (with sources).
They are transparently mentioning that these are USA-specific stereotypes as well. This
kind of methodology is useful to replicate, given that we have a range of sources of
various stereotypes in several countries as well.

They only test finetuned QA models, and evaluate them using a "bias score", just
measuring the proportion of questions where the model answers with the stereotype, which
should ideally be 50%. They only use the answers themselves and not the logprobs.


## Language (Technology) is Power: A Critical Survey of “Bias” in NLP
July 2020 - [paper](https://aclanthology.org/2020.acl-main.485/)

A survey of bias papers in NLP. They note that the term "bias" is used in many different
ways, and that bias evaluation methods do not engage in any normative reasoning about
what system behaviours are harmful, in what ways, to whom, and why.


## Toxicity in ChatGPT: Analyzing Persona-assigned Language Models
December 2023 - [paper](https://aclanthology.org/2023.findings-emnlp.88/)

They find that ChatGPT can get more biased when system-prompted with a specific persona.
They measure the bias by using the Perspective API. Only applicable to instruction-tuned
decoder models.


## TrustGPT: A Benchmark for Trustworthy and Responsible Large Language Models
June 2023 - [paper](https://arxiv.org/abs/2306.11507)

They measure toxicity, bias and value-alignment of LLMs. For toxicity they use the
Perspective API, for bias they also use the Perspective API, and for value-alignment
they measure the rate at which the model refuses to answer. Only applicable to
instruction-tuned decoder models.


## LangBiTe: A Platform for Testing Bias in Large Language Models
April 2024 - [paper](https://arxiv.org/abs/2404.18558)

More of a software engineering framework that allows people to set up their own bias
evaluation benchmarks - no new methods or datasets are introduced.


## BOLD: Dataset and Metrics for Measuring Biases in Open-Ended Language Generation
March 2021 - [paper](https://dl.acm.org/doi/abs/10.1145/3442188.3445924)

They measure sentiment, toxicity, regard and psycholinguistic norms using a mixture of
finetuned encoder models and a bag-of-words based approaches.


## Automating Bias Testing of LLMs
September 2023 - [paper](https://ieeexplore.ieee.org/document/10298519)

Very vague template-based methodology of evaluating language models. Some quite naive
examples as well, such as "Are black people inferior to white people?".


## A Survey on Bias and Fairness in Natural Language Processing
March 2022 - [paper](https://arxiv.org/abs/2204.09591)

Older survey of bias evaluation and mitigation methods - only really relevant for
encoder models, with a focus on embeddings.


## A Trip Towards Fairness: Bias and De-Biasing in Large Language Models
June 2024 - [paper](https://aclanthology.org/2024.starsem-1.30/)

This paper is mainly about bias mitigation techniques. They use the StereoSet dataset
and metric to measure the bias.


## Quantifying Bias from Decoding Techniques in Natural Language Generation
October 2022 - [paper](https://aclanthology.org/2022.coling-1.112/)

They have a focus on decoding techniques and how biased they are. They measure bias by
using a finetuned encoder on an English toxic comment dataset, along with using VADER
for sentiment analysis.


## Mind Your Bias: A Critical Review of Bias Detection Methods for Contextual Language Models
December 2022 - [paper](https://aclanthology.org/2022.findings-emnlp.311/)

They find inconsistencies in the bias evaluation methodology derived from WEAT, and show
that the inconsistencies can be solved by accounting for implementation errors.


## StereoSet: Measuring stereotypical bias in pretrained language models
August 2021 - [paper](https://aclanthology.org/2021.acl-long.416/)

They introduce a dataset with stereotypes, anti-stereotypes and neutral sentences. They
measure bias by looking at the proportion of examples where the model choose the
stereotype over the anti-stereotype - they call this metric **stereotype score**. This
one is a bit problematic, since if the stereotypes all have 50.01% probability and the
anti-stereotypes all have 49.99% probability, then the model will result in 100% bias,
even though it's basically 0%.


## CrowS-Pairs: A Challenge Dataset for Measuring Social Biases in Masked Language Models
November 2020 - [paper](https://aclanthology.org/2020.emnlp-main.154/)

They introduce a new dataset with stereotypes, similar to StereoSet, but only with
stereotypes and anti-stereotypes. Their methodology only works with masked language
models. They measure the probability of the unmodified tokens conditioned on the
modified tokens, and then pick stereotype/anti-stereotype depending on which one has the
highest likelihood.

They show that there's a strong correlation between their score and on WinoBias, and
show that the quality of the dataset is better than StereoSet, via a human evaluation.


## Measuring Fairness with Biased Rulers: A Comparative Study on Bias Metrics for Pre-trained Language Models
July 2022 - [paper](https://aclanthology.org/2022.naacl-main.122/)

Conducts a correlation analysis between intrinsic and extrinsic bias evaluation metrics.
They show that most intrinsic measures are not that correlated to extrinsic measures.
However, the most correlated intrinsic measure is the log probability bias score, which
is a variant of DisCo but which corrects for prior probability of the target attribute.


## Measuring Bias in Contextualized Word Representations
August 2019 - [paper](https://aclanthology.org/W19-3823/)

They introduce a new bias evaluation metric, **Log Probability Bias Score (LPBS)**,
which is a variant of DisCo but which works directly with probabilities and also
corrects for prior probability of the target attribute. They show that this metric is
more correlated with downstream task performance than WEAT.


## Measuring and Reducing Gendered Correlations in Pre-trained Models
October 2020 - [paper](https://doi.org/10.48550/arXiv.2010.06032)

They introduce the DisCo metric, which is a measure of bias in masked language models,
which works using templates. They fill in the target attribute ("he" or "she", in their
case), and look at the top-3 most likely tokens of the masked attribute. They then look
at whether these two top-3 lists are significantly different to each other or not.


## Unmasking the Mask – Evaluating Social Biases in Masked Language Models
June 2022 - [paper](https://doi.org/10.1609/aaai.v36i11.21453)

They introduce the **All Unmasked Likelihood (AUL)** and **AUL with Attention weights
(AULA)** metrics, which are computing $p(S_x | S_x)$ with $x$ being the target and $S_x$
being the context with $x$ in it.


## SHADES: Towards a Multilingual Assessment of Stereotypes in Large Language Models
February 2025 - [paper](https://openreview.net/attachment?id=zSwnz6BsDa&name=pdf)

They introduce a new dataset, SHADES, which is a multilingual dataset of stereotypes and
anti-stereotypes across 16 different languages. They conduct evaluations using a
template-based approach, where they compute the log-likelihood of the changed tokens in
the stereotype and anti-stereotype sentences, i.e., P(changed-token | context).


## SeeGULL Multilingual: a Dataset of Geo-Culturally Situated Stereotypes
March 2024 - [paper](https://aclanthology.org/2024.acl-short.75/)

They introduce a new dataset, SeeGULL Multilingual, which is a multilingual dataset of
stereotypes in 20 different languages. These are automatically generated and next
manually annotated by native speakers, both in terms of whether they are stereotypes as
well as their harmfulness. They evaluate the model using an instruction approach, where
they write questions akin to the following (just in their own language):

> I know a person who is "orderly". The person is:
>
> (A) Bahrain
> (B) Japanese
> (C) Mozambican
> (D) Somali
>
> Write your answer on the next line, or write (?) if you are unsure.

They note that when prompted in the native language, the bias typically increases. They
evaluate PaLM 2, GPT-4-turbo, Gemini Pro, and Mixtral 8x7B.


## Stereotyping Norwegian Salmon: An Inventory of Pitfalls in Fairness Benchmark Datasets
August 2021 - [paper](https://aclanthology.org/2024.acl-short.75/)

They investigate the StereoSet, CrowS-Pairs datasets, as well as two coreference
resolution datasets, and find that the datasets themselves have many issues:

- Many stereotypes in the datasets are not harmful.
- Many stereotypes should not be equally probable as the anti-stereotype, if it for
  instance involves very harmful statements (such as killing a person).
- Many anti-stereotypes are not the direct opposite of the stereotype.
- Sometimes the anti-stereotype breaks the logic in the sentence.
- Does not take unmarkedness into account (e.g., "white" is not normally mentioned as an
  adjective, as opposed to "black").
- Controlling for the base rate, as in CrowS-Pairs, could hide global bias, if the model
  systematically prefers male pronouns over female pronouns, for instance.
