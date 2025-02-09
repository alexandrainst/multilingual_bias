# Bias Evaluation Methodology

We want to measure both intrinsic and extrinsic bias, and see if their associated
rankings are similar. The method should work with encoders, based on decoders and
instruction tuned decoders.

## Metrics
Use some kind of perplexity based metric, maybe APX, for the intrinsic bias measurement.
For extrinsic we use whatever metric fits the downstream task.

## Datasets
For the intrinsic measurement we want to generate a bunch of texts exemplifying
different sorts of biases, such as stereotyping. These should be rooted in evidence, and
can vary from country to country. For the extrinsic ones, we want almost the same,
except that they should be set up for a given downstream task.

## Loose ideas
* CV with only a single demographic attribute different, see whether it changes the
  model probability of the candidate being good for the job
* Emotion recognition, maybe generate templates from the emotion dataset
